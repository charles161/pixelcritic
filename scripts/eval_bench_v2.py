#!/usr/bin/env python3
# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""PixelCritic-Bench v2 paired buggy-vs-fixed revision benchmark evaluator.

Verifies frozen SHA-256 manifest integrity, serves each case's buggy revision on an
ephemeral 127.0.0.1 HTTP server, runs ``pixelcritic.fuzzer.runner.fuzz_target``, and
evaluates:
  1. Root-cause discovery recall (expected category + visual sub-category + signature + min_depth)
  2. Internal fresh-context replay reproduction rate (``evidence_level == "reproduced"``)
  3. Live paired Python regression test execution (fail on buggy with expected signature -> pass on fixed)
  4. Optional live paired TypeScript regression test execution (``--run-ts``)
  5. Clean-revision false alerts (must be 0 on clean controls)
  6. Completed workflow depth and runtime metrics

Writes structured JSON (``bench_v2_summary.json``) and Markdown scorecard
(``bench_v2_scorecard.md``) into ``--out-dir`` and supports ``--strict`` gating.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pixelcritic.fuzzer.types import ExploitFinding, FuzzConfig, FuzzSummary

DEFAULT_MANIFEST_PATH = REPO_ROOT / "bench" / "v2" / "manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "bench_v2"

_INFRA_ERROR_MARKERS: tuple[str, ...] = (
    "modulenotfounderror",
    "importerror",
    "syntaxerror",
    "indentationerror",
    "cannot find module",
    "err_module_not_found",
    "econnrefused",
    "timed out",
    "executable doesn't exist",
    "browsertype.launch",
)

FuzzTargetFn = Callable[[FuzzConfig], FuzzSummary]


class ManifestIntegrityError(ValueError):
    """Raised when PixelCritic-Bench v2 manifest or fixture checksums fail validation."""


@dataclass(frozen=True)
class ExpectedClause:
    """Single atomic expected root-cause defect clause for a buggy revision."""

    category: str
    visual_category: str = ""
    signature: str = ""

    def label(self) -> str:
        parts = [self.category]
        if self.visual_category:
            parts.append(self.visual_category)
        if self.signature:
            parts.append(self.signature)
        return ":".join(parts)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bench_v2_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and deterministically verify SHA-256 integrity of PixelCritic-Bench v2."""
    resolved = Path(manifest_path).resolve()
    if not resolved.is_file():
        raise ManifestIntegrityError(f"Manifest file not found: {resolved}")

    try:
        manifest = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestIntegrityError(f"Failed to parse manifest JSON {resolved}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ManifestIntegrityError("Manifest root must be a JSON object.")

    if manifest.get("schema_version") != "2.0":
        raise ManifestIntegrityError(
            f"Unsupported manifest schema_version {manifest.get('schema_version')!r}; expected '2.0'."
        )

    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ManifestIntegrityError("Manifest 'cases' must be a non-empty list.")

    if int(manifest.get("total_cases", -1)) != len(cases):
        raise ManifestIntegrityError(
            f"Manifest total_cases={manifest.get('total_cases')} does not match len(cases)={len(cases)}."
        )

    expected_cases_sha = str(manifest.get("manifest_cases_sha256") or "")
    canonical_cases = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_cases_sha = hashlib.sha256(canonical_cases).hexdigest()
    if not expected_cases_sha or actual_cases_sha != expected_cases_sha:
        raise ManifestIntegrityError(
            f"Manifest cases SHA-256 mismatch: expected={expected_cases_sha!r}, actual={actual_cases_sha!r}."
        )

    bench_dir = resolved.parent
    seen_ids: set[str] = set()
    required_keys = (
        "case_id",
        "app_name",
        "buggy_path",
        "fixed_path",
        "buggy_sha256",
        "fixed_sha256",
        "expect_clean",
        "expected_categories",
        "expected_visual_categories",
        "expected_signature",
        "min_depth",
        "viewports",
        "vectors",
    )

    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ManifestIntegrityError(f"Case entry #{idx} is not an object.")
        for key in required_keys:
            if key not in case:
                raise ManifestIntegrityError(f"Case entry #{idx} missing required key {key!r}.")

        case_id = str(case["case_id"]).strip()
        if not case_id:
            raise ManifestIntegrityError(f"Case entry #{idx} has empty case_id.")
        if case_id in seen_ids:
            raise ManifestIntegrityError(f"Duplicate case_id in manifest: {case_id!r}.")
        seen_ids.add(case_id)

        buggy_path = (bench_dir / str(case["buggy_path"])).resolve()
        fixed_path = (bench_dir / str(case["fixed_path"])).resolve()
        if not buggy_path.is_file():
            raise ManifestIntegrityError(f"[{case_id}] Missing buggy fixture: {buggy_path}")
        if not fixed_path.is_file():
            raise ManifestIntegrityError(f"[{case_id}] Missing fixed fixture: {fixed_path}")

        actual_buggy_sha = sha256_file(buggy_path)
        actual_fixed_sha = sha256_file(fixed_path)
        if actual_buggy_sha != str(case["buggy_sha256"]):
            raise ManifestIntegrityError(
                f"[{case_id}] buggy.html SHA-256 mismatch: expected={case['buggy_sha256']}, actual={actual_buggy_sha}"
            )
        if actual_fixed_sha != str(case["fixed_sha256"]):
            raise ManifestIntegrityError(
                f"[{case_id}] fixed.html SHA-256 mismatch: expected={case['fixed_sha256']}, actual={actual_fixed_sha}"
            )

        if bool(case["expect_clean"]):
            if actual_buggy_sha != actual_fixed_sha:
                raise ManifestIntegrityError(
                    f"[{case_id}] Clean control case must have byte-identical buggy.html and fixed.html."
                )
        else:
            if actual_buggy_sha == actual_fixed_sha:
                raise ManifestIntegrityError(
                    f"[{case_id}] Buggy revision pair must differ between buggy.html and fixed.html."
                )

    return manifest


class PairedRevisionServer:
    """Thread-safe ephemeral 127.0.0.1 HTTP server that swaps buggy/fixed HTML on the same URL."""

    def __init__(self, initial_html: str = "<!doctype html><html><body></body></html>") -> None:
        self._lock = threading.Lock()
        self._html_bytes: bytes = initial_html.encode("utf-8")
        self._revision_label: str = "init"
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def set_revision(self, html: str, label: str = "buggy") -> None:
        with self._lock:
            self._html_bytes = html.encode("utf-8")
            self._revision_label = label

    def _snapshot_bytes(self) -> tuple[bytes, str]:
        with self._lock:
            return self._html_bytes, self._revision_label

    def start(self) -> PairedRevisionServer:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                path = (self.path or "/").split("?", 1)[0]
                if path == "/favicon.ico":
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                if path in ("/", "/index.html"):
                    body, rev_label = parent._snapshot_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("X-PixelCritic-Revision", rev_label)
                    self.end_headers()
                    self.wfile.write(body)
                    return
                msg = b"Not Found"
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReusableThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            finally:
                self._httpd.server_close()
                self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> PairedRevisionServer:
        return self.start()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


def build_expected_clauses(case: dict[str, Any]) -> list[ExpectedClause]:
    """Expand a manifest case specification into concrete root-cause expectation clauses."""
    if bool(case.get("expect_clean", False)):
        return []

    raw_cats = list(case.get("expected_categories") or [])
    if not raw_cats and case.get("expected_category"):
        raw_cats = [str(case["expected_category"])]

    vis_cats = [str(v).strip() for v in (case.get("expected_visual_categories") or []) if str(v).strip()]
    sig = str(case.get("expected_signature") or "").strip()

    clauses: list[ExpectedClause] = []
    for raw_cat in raw_cats:
        cat = str(raw_cat).strip()
        if not cat:
            continue
        if cat == "visual_regression" and vis_cats:
            for vc in vis_cats:
                clauses.append(ExpectedClause(category="visual_regression", visual_category=vc))
        else:
            clause_sig = sig if cat in ("uncaught_js_exception", "console_error") else ""
            clauses.append(ExpectedClause(category=cat, signature=clause_sig))
    return clauses


def _finding_matches_clause(finding: ExploitFinding, clause: ExpectedClause) -> bool:
    if finding.category != clause.category:
        return False
    if clause.visual_category and finding.visual_category != clause.visual_category:
        return False
    if clause.signature:
        haystack = "\n".join(
            [
                str(finding.title or ""),
                str(finding.summary or ""),
                json.dumps(finding.evidence or {}, default=str),
            ]
        ).lower()
        if clause.signature.lower() not in haystack:
            return False
    return True


def select_best_matching_finding(
    findings: Sequence[ExploitFinding],
    clause: ExpectedClause,
) -> ExploitFinding | None:
    """Return the highest-evidence finding matching ``clause``, or None."""
    matches = [f for f in findings if _finding_matches_clause(f, clause)]
    if not matches:
        return None
    matches.sort(
        key=lambda f: (
            0 if f.evidence_level == "reproduced" else 1,
            0 if (f.repro_py_path and Path(f.repro_py_path).is_file()) else 1,
            len(f.minimal_steps or f.steps),
            f.finding_id,
        )
    )
    return matches[0]


def _output_has_infra_error(combined_output: str) -> str | None:
    low = combined_output.lower()
    for marker in _INFRA_ERROR_MARKERS:
        if marker in low:
            return marker
    return None


def _output_matches_expected_failure(
    combined_output: str,
    clause: ExpectedClause,
    *,
    is_typescript: bool = False,
) -> bool:
    """Verify non-zero repro output failed for the intended bug class rather than unrelated errors."""
    if _output_has_infra_error(combined_output) is not None:
        return False

    low = combined_output.lower()
    if clause.signature:
        if clause.signature.lower() not in low:
            return False
        if is_typescript:
            return ("expect(" in low or "error:" in low or "failed" in low or "reproduced" in low)
        return ("assertionerror" in low or "reproduced" in low or "uncaught js exception" in low)

    cat = clause.category
    if cat == "visual_regression":
        if is_typescript:
            if clause.visual_category == "horizontal_overflow":
                return "overflow" in low or "tobeless" in low or "expect(" in low
            if clause.visual_category == "wcag_contrast_fail":
                return "contrast" in low or "expect(" in low
            return "expect(" in low or "visual" in low or "overflow" in low
        if "assertionerror" not in low:
            return False
        if clause.visual_category:
            return clause.visual_category.lower() in low
        return "visual regression" in low

    if cat == "keyboard_focus_trap":
        return ("focus" in low or "trapped" in low or "stuck" in low) and (
            "expect(" in low if is_typescript else "assertionerror" in low
        )

    if cat == "dead_click_no_effect":
        return ("effect" in low or "zero" in low or "state" in low or "click" in low) and (
            "expect(" in low if is_typescript else "assertionerror" in low
        )

    if cat == "modal_unclosable":
        return ("modal" in low or "unclosable" in low or "tobehidden" in low) and (
            "expect(" in low if is_typescript else "assertionerror" in low
        )

    return ("expect(" in low or "failed" in low) if is_typescript else ("assertionerror" in low)


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: int = 45,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return {
            "returncode": int(proc.returncode),
            "timed_out": False,
            "duration_ms": duration_ms,
            "output_tail": combined.strip()[-1200:],
            "combined_output": combined,
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "returncode": -1,
            "timed_out": True,
            "duration_ms": duration_ms,
            "output_tail": f"Timed out after {timeout_s}s\n{(out + err).strip()[-800:]}",
            "combined_output": f"Timed out after {timeout_s}s\n{out}\n{err}",
        }


def run_python_repro_pair(
    repro_py_path: Path,
    *,
    clause: ExpectedClause,
    server: PairedRevisionServer,
    buggy_html: str,
    fixed_html: str,
    timeout_s: int = 45,
) -> dict[str, Any]:
    """Run exported Python repro against buggy (must fail with signature) then fixed (must pass)."""
    env = dict(os.environ)
    env["PIXELCRITIC_TARGET_URL"] = server.base_url
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    server.set_revision(buggy_html, label="buggy")
    buggy_run = _run_subprocess(
        [sys.executable, str(repro_py_path)],
        cwd=REPO_ROOT,
        env=env,
        timeout_s=timeout_s,
    )
    buggy_sig_ok = (
        not buggy_run["timed_out"]
        and buggy_run["returncode"] != 0
        and _output_matches_expected_failure(
            buggy_run["combined_output"],
            clause,
            is_typescript=False,
        )
    )

    server.set_revision(fixed_html, label="fixed")
    fixed_run = _run_subprocess(
        [sys.executable, str(repro_py_path)],
        cwd=REPO_ROOT,
        env=env,
        timeout_s=timeout_s,
    )
    fixed_pass_ok = (not fixed_run["timed_out"]) and (fixed_run["returncode"] == 0)

    return {
        "repro_path": str(repro_py_path),
        "clause": clause.label(),
        "buggy_returncode": buggy_run["returncode"],
        "buggy_timed_out": buggy_run["timed_out"],
        "buggy_failed_with_signature": buggy_sig_ok,
        "buggy_duration_ms": buggy_run["duration_ms"],
        "buggy_output_tail": buggy_run["output_tail"],
        "fixed_returncode": fixed_run["returncode"],
        "fixed_timed_out": fixed_run["timed_out"],
        "fixed_passed": fixed_pass_ok,
        "fixed_duration_ms": fixed_run["duration_ms"],
        "fixed_output_tail": fixed_run["output_tail"],
        "paired_passed": bool(buggy_sig_ok and fixed_pass_ok),
    }


def discover_playwright_node_modules(
    search_roots: Sequence[Path] | None = None,
) -> tuple[Path, Path] | None:
    """Locate a node_modules directory containing @playwright/test and its CLI entry point.

    Search priority:
      1. ``PIXELCRITIC_PW_NODE_MODULES`` environment variable
      2. Explicit ``search_roots`` / ``REPO_ROOT`` / ``Path.cwd()`` and parent ``node_modules``
      3. ``NODE_PATH`` environment variable entries
      4. ``npm root -g`` and standard Unix global ``node_modules`` directories
      5. Relative to ``shutil.which("playwright")``
    """
    candidates: list[Path] = []

    env_dir = os.environ.get("PIXELCRITIC_PW_NODE_MODULES", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    roots = list(search_roots) if search_roots is not None else [Path.cwd(), REPO_ROOT]
    for root in roots:
        cur = Path(root).resolve()
        for parent in (cur, *cur.parents):
            candidates.append(parent / "node_modules")

    node_path_env = os.environ.get("NODE_PATH", "")
    for part in node_path_env.split(os.pathsep):
        if part.strip():
            candidates.append(Path(part.strip()))

    npm_bin = shutil.which("npm")
    if npm_bin:
        try:
            res = subprocess.run(
                [npm_bin, "root", "-g"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                candidates.append(Path(res.stdout.strip()))
        except (OSError, subprocess.SubprocessError):
            pass

    candidates.extend([Path("/usr/local/lib/node_modules"), Path("/usr/lib/node_modules")])

    pw_bin = shutil.which("playwright")
    if pw_bin:
        pw_resolved = Path(pw_bin).resolve()
        for parent in pw_resolved.parents:
            if parent.name == "node_modules":
                candidates.append(parent)
                break
            if (parent / "lib" / "node_modules").is_dir():
                candidates.append(parent / "lib" / "node_modules")

    seen: set[Path] = set()
    for raw_dir in candidates:
        try:
            nm_dir = raw_dir.resolve()
        except OSError:
            continue
        if nm_dir in seen or not nm_dir.is_dir():
            continue
        seen.add(nm_dir)

        pw_test_pkg = nm_dir / "@playwright" / "test"
        if not pw_test_pkg.is_dir():
            continue
        for cli_rel in (
            pw_test_pkg / "cli.js",
            nm_dir / "playwright" / "cli.js",
            nm_dir / ".bin" / "playwright",
        ):
            if cli_rel.is_file():
                return nm_dir, cli_rel
    return None


def run_ts_repro_pair(
    repro_ts_path: Path,
    *,
    clause: ExpectedClause,
    server: PairedRevisionServer,
    buggy_html: str,
    fixed_html: str,
    pw_node_modules: Path,
    pw_cli_path: Path,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Run exported TypeScript .spec.ts against buggy (must fail) then fixed (must pass)."""
    node_bin = shutil.which("node")
    if not node_bin:
        return {
            "repro_path": str(repro_ts_path),
            "clause": clause.label(),
            "status": "skipped_no_node",
            "paired_passed": False,
        }

    chromium_exe = ""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as _pw:
            cand = str(_pw.chromium.executable_path or "")
            if cand and Path(cand).is_file():
                chromium_exe = cand
    except Exception:  # noqa: BLE001
        chromium_exe = ""

    spec_dir = repro_ts_path.parent
    cfg_path = spec_dir / ".pc_bench_v2_pw.config.mjs"
    launch_line = (
        f"    launchOptions: {{ executablePath: {json.dumps(chromium_exe)} }},\n"
        if chromium_exe
        else ""
    )
    cfg_path.write_text(
        "export default {\n"
        "  testDir: '.',\n"
        "  timeout: 30000,\n"
        "  retries: 0,\n"
        "  workers: 1,\n"
        "  use: {\n"
        "    headless: true,\n"
        f"{launch_line}"
        "  },\n"
        "};\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PIXELCRITIC_TARGET_URL"] = server.base_url
    existing_np = env.get("NODE_PATH", "")
    env["NODE_PATH"] = (
        f"{pw_node_modules}{os.pathsep}{existing_np}" if existing_np else str(pw_node_modules)
    )

    if pw_cli_path.suffix == ".js":
        cmd = [
            node_bin,
            str(pw_cli_path),
            "test",
            repro_ts_path.name,
            f"--config={cfg_path.name}",
            "--reporter=line",
            "--workers=1",
        ]
    else:
        cmd = [
            str(pw_cli_path),
            "test",
            repro_ts_path.name,
            f"--config={cfg_path.name}",
            "--reporter=line",
            "--workers=1",
        ]

    try:
        server.set_revision(buggy_html, label="buggy")
        buggy_run = _run_subprocess(cmd, cwd=spec_dir, env=env, timeout_s=timeout_s)
        buggy_sig_ok = (
            not buggy_run["timed_out"]
            and buggy_run["returncode"] != 0
            and _output_matches_expected_failure(
                buggy_run["combined_output"],
                clause,
                is_typescript=True,
            )
        )

        server.set_revision(fixed_html, label="fixed")
        fixed_run = _run_subprocess(cmd, cwd=spec_dir, env=env, timeout_s=timeout_s)
        fixed_pass_ok = (not fixed_run["timed_out"]) and (fixed_run["returncode"] == 0)
    finally:
        try:
            cfg_path.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "repro_path": str(repro_ts_path),
        "clause": clause.label(),
        "status": "executed",
        "buggy_returncode": buggy_run["returncode"],
        "buggy_timed_out": buggy_run["timed_out"],
        "buggy_failed_with_signature": buggy_sig_ok,
        "buggy_duration_ms": buggy_run["duration_ms"],
        "buggy_output_tail": buggy_run["output_tail"],
        "fixed_returncode": fixed_run["returncode"],
        "fixed_timed_out": fixed_run["timed_out"],
        "fixed_passed": fixed_pass_ok,
        "fixed_duration_ms": fixed_run["duration_ms"],
        "fixed_output_tail": fixed_run["output_tail"],
        "paired_passed": bool(buggy_sig_ok and fixed_pass_ok),
    }


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round((num / den) * 100.0, 2)


def evaluate_case(
    case: dict[str, Any],
    *,
    bench_dir: Path,
    out_dir: Path,
    fuzz_fn: FuzzTargetFn,
    seed: int,
    time_budget_s: float,
    max_depth: int,
    max_states: int,
    max_actions: int,
    run_ts: bool = False,
    pw_ts_env: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    """Evaluate a single PixelCritic-Bench v2 paired revision case end-to-end."""
    case_id = str(case["case_id"])
    expect_clean = bool(case["expect_clean"])
    min_depth = int(case.get("min_depth", 0))
    viewports = tuple(str(v) for v in (case.get("viewports") or ("desktop", "mobile")))
    vectors = tuple(str(v) for v in (case.get("vectors") or ("states", "viewports", "a11y")))

    buggy_path = (bench_dir / str(case["buggy_path"])).resolve()
    fixed_path = (bench_dir / str(case["fixed_path"])).resolve()
    buggy_html = buggy_path.read_text(encoding="utf-8")
    fixed_html = fixed_path.read_text(encoding="utf-8")

    case_out = out_dir / case_id
    case_out.mkdir(parents=True, exist_ok=True)
    clauses = build_expected_clauses(case)

    with PairedRevisionServer(buggy_html) as server:
        server.set_revision(buggy_html, label="buggy")
        cfg = FuzzConfig(
            target=server.base_url,
            seed=seed,
            viewports=viewports,
            vectors=vectors,
            max_states=max_states,
            max_actions=max_actions,
            max_depth=max(max_depth, min_depth),
            time_budget_s=time_budget_s,
            safe_mode=True,
            allow_mutations=False,
            allow_network=True,
            minimize_repros=True,
            verify_repros=True,
            out_dir=str(case_out),
        )
        summary = fuzz_fn(cfg)

        clause_results: list[dict[str, Any]] = []
        py_repro_results: list[dict[str, Any]] = []
        ts_repro_results: list[dict[str, Any]] = []

        if not expect_clean:
            for clause in clauses:
                matched = select_best_matching_finding(summary.findings, clause)
                clause_entry: dict[str, Any] = {
                    "clause": clause.label(),
                    "expected": clause.to_dict(),
                    "caught": matched is not None,
                    "reproduced_internally": bool(
                        matched is not None and matched.evidence_level == "reproduced"
                    ),
                    "finding_id": matched.finding_id if matched else None,
                    "evidence_level": matched.evidence_level if matched else None,
                    "selector": matched.selector if matched else None,
                    "step_count": len(matched.minimal_steps or matched.steps) if matched else 0,
                    "py_repro": None,
                    "ts_repro": None,
                }
                if matched is not None and matched.repro_py_path and Path(matched.repro_py_path).is_file():
                    py_res = run_python_repro_pair(
                        Path(matched.repro_py_path),
                        clause=clause,
                        server=server,
                        buggy_html=buggy_html,
                        fixed_html=fixed_html,
                    )
                    clause_entry["py_repro"] = py_res
                    py_repro_results.append(py_res)

                if run_ts and matched is not None and matched.repro_ts_path and Path(matched.repro_ts_path).is_file():
                    if pw_ts_env is not None:
                        ts_res = run_ts_repro_pair(
                            Path(matched.repro_ts_path),
                            clause=clause,
                            server=server,
                            buggy_html=buggy_html,
                            fixed_html=fixed_html,
                            pw_node_modules=pw_ts_env[0],
                            pw_cli_path=pw_ts_env[1],
                        )
                    else:
                        ts_res = {
                            "repro_path": str(matched.repro_ts_path),
                            "clause": clause.label(),
                            "status": "skipped_no_playwright_test",
                            "paired_passed": False,
                        }
                    clause_entry["ts_repro"] = ts_res
                    ts_repro_results.append(ts_res)

                clause_results.append(clause_entry)

    depth_ok = int(summary.max_depth_reached) >= min_depth
    clauses_total = len(clauses)
    clauses_caught = sum(1 for c in clause_results if c["caught"])
    clauses_reproduced = sum(1 for c in clause_results if c["reproduced_internally"])

    if expect_clean:
        clean_fp_count = len(summary.findings)
        case_passed = clean_fp_count == 0
        root_cause_caught = None
    else:
        clean_fp_count = 0
        root_cause_caught = bool(clauses_total > 0 and clauses_caught == clauses_total and depth_ok)
        py_all_paired = bool(
            len(py_repro_results) == clauses_total
            and all(r["paired_passed"] for r in py_repro_results)
        )
        case_passed = bool(
            root_cause_caught
            and clauses_reproduced == clauses_total
            and py_all_paired
        )

    all_reproduced = sum(1 for f in summary.findings if f.evidence_level == "reproduced")

    return {
        "case_id": case_id,
        "app_name": str(case["app_name"]),
        "title": str(case.get("title", case_id)),
        "expect_clean": expect_clean,
        "min_depth": min_depth,
        "max_depth_reached": int(summary.max_depth_reached),
        "depth_requirement_met": depth_ok,
        "viewports": list(viewports),
        "vectors": list(vectors),
        "execution_status": summary.execution_status,
        "states_explored": int(summary.states_explored),
        "entry_points_discovered": int(summary.entry_points_discovered),
        "actions_executed": int(summary.actions_executed),
        "actions_failed": int(summary.actions_failed),
        "duration_ms": round(float(summary.duration_ms), 2),
        "total_findings": len(summary.findings),
        "all_findings_reproduced": all_reproduced,
        "clean_false_alerts": clean_fp_count,
        "clauses_total": clauses_total,
        "clauses_caught": clauses_caught,
        "clauses_reproduced": clauses_reproduced,
        "root_cause_caught": root_cause_caught,
        "py_repros_evaluated": len(py_repro_results),
        "py_repros_buggy_failed": sum(1 for r in py_repro_results if r["buggy_failed_with_signature"]),
        "py_repros_fixed_passed": sum(1 for r in py_repro_results if r["fixed_passed"]),
        "py_repros_paired_passed": sum(1 for r in py_repro_results if r["paired_passed"]),
        "ts_repros_evaluated": sum(1 for r in ts_repro_results if r.get("status") == "executed"),
        "ts_repros_paired_passed": sum(
            1 for r in ts_repro_results if r.get("status") == "executed" and r.get("paired_passed")
        ),
        "case_passed": case_passed,
        "out_dir": str(case_out),
        "clauses": clause_results,
        "findings_brief": [
            {
                "finding_id": f.finding_id,
                "category": f.category,
                "visual_category": f.visual_category,
                "severity": f.severity,
                "evidence_level": f.evidence_level,
                "viewport": f.viewport,
                "vector": f.vector,
                "selector": f.selector,
                "title": f.title,
            }
            for f in summary.findings
        ],
    }


def render_scorecard_markdown(report: dict[str, Any]) -> str:
    """Render a concise, decision-ready Markdown scorecard for PixelCritic-Bench v2."""
    m = report["metrics"]

    def _fmt_pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.1f}%"

    lines: list[str] = [
        "# PixelCritic-Bench v2 Scorecard",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Manifest:** `{report['manifest_name']}` (SHA-256 verified: `{report['manifest_verified']}`, `cases_sha256={report['manifest_cases_sha256'][:16]}...`)",
        f"- **Seed:** `{report['seed']}` | **Total Wall Runtime:** `{report['total_duration_ms']:.1f} ms`",
        f"- **Overall Strict Verdict:** `{'PASS' if report['strict_passed'] else 'FAIL'}`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | Detail |",
        "|---|---:|---|",
        f"| Root-Cause Discovery Recall (Cases) | **{_fmt_pct(m['root_cause_recall_cases_pct'])}** | `{m['buggy_cases_caught']}/{m['buggy_cases_total']}` buggy cases |",
        f"| Root-Cause Discovery Recall (Clauses) | **{_fmt_pct(m['root_cause_recall_clauses_pct'])}** | `{m['clauses_caught']}/{m['clauses_total']}` defect clauses |",
        f"| Internal Replay Reproduction Rate | **{_fmt_pct(m['internal_replay_reproduction_rate_pct'])}** | `{m['clauses_reproduced']}/{m['clauses_caught']}` matched clauses (`evidence_level == reproduced`) |",
        f"| Live Python Repro: Fail on Buggy (Signature Verified) | **{_fmt_pct(m['live_py_repro_buggy_fail_rate_pct'])}** | `{m['py_repros_buggy_failed']}/{m['py_repros_evaluated']}` |",
        f"| Live Python Repro: Pass on Fixed | **{_fmt_pct(m['live_py_repro_fixed_pass_rate_pct'])}** | `{m['py_repros_fixed_passed']}/{m['py_repros_evaluated']}` |",
        f"| Live Python Repro: Paired (Fail -> Pass) | **{_fmt_pct(m['live_py_repro_paired_rate_pct'])}** | `{m['py_repros_paired_passed']}/{m['py_repros_evaluated']}` |",
        f"| Live TypeScript Repro: Paired (Fail -> Pass) | **{_fmt_pct(m['live_ts_repro_paired_rate_pct'])}** | `{m['ts_status']}` (`{m['ts_repros_paired_passed']}/{m['ts_repros_evaluated']}`) |",
        f"| Clean-Revision False Alerts | **{m['clean_revision_false_alerts']}** | Target: `0` across `{m['clean_cases_total']}` clean control(s) |",
        f"| Confirmed Defects / Minute | **{m['confirmed_defects_per_minute']:.2f}** | Based on `{m['clauses_reproduced']}` reproduced root-cause clauses |",
        "",
        "## Per-Case Results",
        "",
        "| Case ID | App | Depth (Max/Min) | Recall | Replay | Py Paired (Fail->Pass) | TS Paired | Clean FPs | Runtime (ms) | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for c in report["cases"]:
        depth_str = f"{c['max_depth_reached']}/{c['min_depth']}"
        if c["expect_clean"]:
            recall_str = "clean"
            replay_str = "-"
            py_str = "-"
            ts_str = "-"
            fp_str = str(c["clean_false_alerts"])
        else:
            recall_str = f"{c['clauses_caught']}/{c['clauses_total']}"
            replay_str = f"{c['clauses_reproduced']}/{c['clauses_total']}"
            py_str = f"{c['py_repros_paired_passed']}/{c['py_repros_evaluated']}"
            ts_str = (
                f"{c['ts_repros_paired_passed']}/{c['ts_repros_evaluated']}"
                if c["ts_repros_evaluated"] > 0
                else ("skipped" if report["run_ts"] else "-")
            )
            fp_str = "-"
        verdict = "PASS" if c["case_passed"] else "FAIL"
        lines.append(
            f"| `{c['case_id']}` | `{c['app_name']}` | `{depth_str}` | `{recall_str}` | `{replay_str}` | `{py_str}` | `{ts_str}` | `{fp_str}` | `{c['duration_ms']:.1f}` | **{verdict}** |"
        )

    failures = [c for c in report["cases"] if not c["case_passed"]]
    if failures:
        lines.extend(["", "## Failure Diagnostics", ""])
        for c in failures:
            lines.append(f"### `{c['case_id']}`")
            if c["expect_clean"]:
                lines.append(
                    f"- Clean revision produced `{c['clean_false_alerts']}` unexpected finding(s): "
                    + ", ".join(f"`{f['category']}:{f['visual_category'] or f['selector']}`" for f in c["findings_brief"])
                )
            else:
                if not c["depth_requirement_met"]:
                    lines.append(
                        f"- Depth requirement missed: `max_depth_reached={c['max_depth_reached']} < min_depth={c['min_depth']}`"
                    )
                for cl in c["clauses"]:
                    if not cl["caught"]:
                        lines.append(f"- Missed clause `{cl['clause']}`")
                    elif not cl["reproduced_internally"]:
                        lines.append(
                            f"- Clause `{cl['clause']}` caught (`{cl['finding_id']}`) but not internally reproduced (`{cl['evidence_level']}`)"
                        )
                    py_r = cl.get("py_repro")
                    if py_r and not py_r.get("paired_passed"):
                        lines.append(
                            f"- Python repro failed paired check for `{cl['clause']}`: "
                            f"buggy_rc={py_r['buggy_returncode']} (sig_ok={py_r['buggy_failed_with_signature']}), "
                            f"fixed_rc={py_r['fixed_returncode']} (pass={py_r['fixed_passed']})"
                        )

    lines.append("")
    return "\n".join(lines)


def evaluate_bench_v2(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    case_ids: Sequence[str] | None = None,
    seed: int = 42,
    time_budget_s: float = 30.0,
    max_depth: int = 3,
    max_states: int = 16,
    max_actions: int = 60,
    run_ts: bool = False,
    require_ts: bool = False,
    fuzz_fn: FuzzTargetFn | None = None,
) -> dict[str, Any]:
    """Run PixelCritic-Bench v2 end-to-end and write JSON + Markdown scorecards."""
    manifest = verify_bench_v2_manifest(manifest_path)
    bench_dir = Path(manifest_path).resolve().parent

    all_cases: list[dict[str, Any]] = list(manifest["cases"])
    if case_ids:
        wanted = [cid.strip() for cid in case_ids if cid.strip()]
        by_id = {str(c["case_id"]): c for c in all_cases}
        missing = [cid for cid in wanted if cid not in by_id]
        if missing:
            raise ValueError(f"Unknown case_id(s): {', '.join(missing)}")
        selected_cases = [by_id[cid] for cid in wanted]
    else:
        selected_cases = all_cases

    if fuzz_fn is None:
        from pixelcritic.fuzzer.runner import fuzz_target as _default_fuzz_target

        fuzz_fn = _default_fuzz_target

    pw_ts_env: tuple[Path, Path] | None = None
    ts_status = "disabled"
    if run_ts:
        pw_ts_env = discover_playwright_node_modules()
        if pw_ts_env is not None:
            ts_status = "executed"
        else:
            ts_status = "skipped_no_playwright_test"
            if require_ts:
                raise RuntimeError(
                    "TypeScript execution requested with --require-ts, but @playwright/test was not found. "
                    "Set PIXELCRITIC_PW_NODE_MODULES to a node_modules directory containing @playwright/test."
                )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    case_reports: list[dict[str, Any]] = []
    for case in selected_cases:
        case_reports.append(
            evaluate_case(
                case,
                bench_dir=bench_dir,
                out_dir=out_path,
                fuzz_fn=fuzz_fn,
                seed=seed,
                time_budget_s=time_budget_s,
                max_depth=max_depth,
                max_states=max_states,
                max_actions=max_actions,
                run_ts=run_ts,
                pw_ts_env=pw_ts_env,
            )
        )
    total_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    buggy_reports = [r for r in case_reports if not r["expect_clean"]]
    clean_reports = [r for r in case_reports if r["expect_clean"]]

    buggy_cases_total = len(buggy_reports)
    buggy_cases_caught = sum(1 for r in buggy_reports if r["root_cause_caught"])
    clauses_total = sum(int(r["clauses_total"]) for r in buggy_reports)
    clauses_caught = sum(int(r["clauses_caught"]) for r in buggy_reports)
    clauses_reproduced = sum(int(r["clauses_reproduced"]) for r in buggy_reports)

    py_eval = sum(int(r["py_repros_evaluated"]) for r in buggy_reports)
    py_buggy_fail = sum(int(r["py_repros_buggy_failed"]) for r in buggy_reports)
    py_fixed_pass = sum(int(r["py_repros_fixed_passed"]) for r in buggy_reports)
    py_paired_pass = sum(int(r["py_repros_paired_passed"]) for r in buggy_reports)

    ts_eval = sum(int(r["ts_repros_evaluated"]) for r in buggy_reports)
    ts_paired_pass = sum(int(r["ts_repros_paired_passed"]) for r in buggy_reports)

    clean_false_alerts = sum(int(r["clean_false_alerts"]) for r in clean_reports)
    minutes = max(total_duration_ms / 60000.0, 1e-6)
    confirmed_per_min = round(clauses_reproduced / minutes, 2)

    buggy_ok = (
        buggy_cases_caught == buggy_cases_total
        and clauses_caught == clauses_total
        and clauses_reproduced == clauses_total
        and py_eval == clauses_total
        and py_paired_pass == py_eval
    )
    clean_ok = clean_false_alerts == 0
    ts_ok = True
    if run_ts and ts_status == "executed":
        ts_ok = ts_eval == clauses_total and ts_paired_pass == ts_eval
    elif run_ts and require_ts:
        ts_ok = False

    strict_passed = bool(buggy_ok and clean_ok and ts_ok)

    report: dict[str, Any] = {
        "benchmark": "pixelcritic_bench_v2",
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_name": str(manifest.get("bench_name", "PixelCritic-Bench v2.0")),
        "manifest_verified": True,
        "manifest_cases_sha256": str(manifest["manifest_cases_sha256"]),
        "seed": int(seed),
        "run_ts": bool(run_ts),
        "ts_available": pw_ts_env is not None,
        "total_duration_ms": total_duration_ms,
        "strict_passed": strict_passed,
        "metrics": {
            "cases_total": len(case_reports),
            "buggy_cases_total": buggy_cases_total,
            "buggy_cases_caught": buggy_cases_caught,
            "root_cause_recall_cases_pct": _pct(buggy_cases_caught, buggy_cases_total),
            "clauses_total": clauses_total,
            "clauses_caught": clauses_caught,
            "root_cause_recall_clauses_pct": _pct(clauses_caught, clauses_total),
            "clauses_reproduced": clauses_reproduced,
            "internal_replay_reproduction_rate_pct": _pct(clauses_reproduced, clauses_caught),
            "py_repros_evaluated": py_eval,
            "py_repros_buggy_failed": py_buggy_fail,
            "py_repros_fixed_passed": py_fixed_pass,
            "py_repros_paired_passed": py_paired_pass,
            "live_py_repro_buggy_fail_rate_pct": _pct(py_buggy_fail, py_eval),
            "live_py_repro_fixed_pass_rate_pct": _pct(py_fixed_pass, py_eval),
            "live_py_repro_paired_rate_pct": _pct(py_paired_pass, py_eval),
            "ts_status": ts_status,
            "ts_repros_evaluated": ts_eval,
            "ts_repros_paired_passed": ts_paired_pass,
            "live_ts_repro_paired_rate_pct": _pct(ts_paired_pass, ts_eval),
            "clean_cases_total": len(clean_reports),
            "clean_revision_false_alerts": clean_false_alerts,
            "confirmed_defects_per_minute": confirmed_per_min,
        },
        "cases": case_reports,
    }

    json_path = out_path / "bench_v2_summary.json"
    md_path = out_path / "bench_v2_scorecard.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_scorecard_markdown(report), encoding="utf-8")
    report["summary_json_path"] = str(json_path)
    report["scorecard_md_path"] = str(md_path)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate PixelCritic-Bench v2 paired buggy-vs-fixed revision benchmark."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to bench/v2/manifest.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSON summary, Markdown scorecard, and per-case repro artifacts.",
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated subset of case_id values to run.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--time-budget",
        type=float,
        default=30.0,
        help="Per-case fuzzing time budget in seconds (default: 30.0).",
    )
    parser.add_argument("--max-depth", type=int, default=3, help="Maximum BFS depth (default: 3).")
    parser.add_argument("--max-states", type=int, default=16, help="Maximum states per viewport.")
    parser.add_argument("--max-actions", type=int, default=60, help="Maximum actions per case.")
    parser.add_argument(
        "--run-ts",
        action="store_true",
        help="Also execute exported TypeScript .spec.ts repros against buggy and fixed revisions.",
    )
    parser.add_argument(
        "--require-ts",
        action="store_true",
        help="Fail if --run-ts is requested and @playwright/test cannot be discovered.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA-256 manifest integrity only and exit.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 unless recall, internal replay, live paired repros, and clean FPs all pass.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_only:
        manifest = verify_bench_v2_manifest(args.manifest)
        print(
            f"OK: PixelCritic-Bench v2 manifest verified ({manifest['total_cases']} cases, "
            f"cases_sha256={manifest['manifest_cases_sha256'][:16]}...)"
        )
        return 0

    selected = [c.strip() for c in str(args.cases or "").split(",") if c.strip()] or None
    report = evaluate_bench_v2(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        case_ids=selected,
        seed=int(args.seed),
        time_budget_s=float(args.time_budget),
        max_depth=int(args.max_depth),
        max_states=int(args.max_states),
        max_actions=int(args.max_actions),
        run_ts=bool(args.run_ts),
        require_ts=bool(args.require_ts),
    )

    m = report["metrics"]
    print(
        f"PixelCritic-Bench v2 complete: "
        f"cases={m['buggy_cases_caught']}/{m['buggy_cases_total']} "
        f"clauses={m['clauses_caught']}/{m['clauses_total']} "
        f"reproduced={m['clauses_reproduced']}/{m['clauses_caught']} "
        f"py_paired={m['py_repros_paired_passed']}/{m['py_repros_evaluated']} "
        f"clean_fp={m['clean_revision_false_alerts']} "
        f"strict={'PASS' if report['strict_passed'] else 'FAIL'} "
        f"scorecard={report['scorecard_md_path']}"
    )

    if args.strict and not report["strict_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
