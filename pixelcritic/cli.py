# Copyright 2026 PixelCritic Contributors
# Licensed under the Apache License, Version 2.0

"""Command-line interface for PixelCritic visual auditing, DOM pruning, CSS verification, and benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pixelcritic.dom_pruner import MAX_DOM_BYTES
from pixelcritic.runtime.backends import (
    HuggingFaceVLMBackend,
    InferenceBackend,
    OpenAICompatBackend,
)
from pixelcritic.runtime.loop import (
    AuditRunResult,
    audit_target,
    prune_target_dom,
    verify_target_css_patches,
)
from pixelcritic.schema import AuditMode

_VERDICT_ORDER: dict[str, int] = {
    "clean": 0,
    "needs_polish": 1,
    "broken": 2,
    "error": 3,
}


def _normalize_ollama_base_url(raw_url: str | None) -> str:
    base = (raw_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    if base.endswith("/chat/completions") or base.endswith("/v1"):
        return base
    return f"{base}/v1"


def _resolve_backend(
    backend_name: str,
    model: str | None,
    base_url: str | None,
    lora: str | None = None,
) -> tuple[InferenceBackend | None, bool]:
    kind = backend_name.strip().lower()
    if kind in ("deterministic", "oracle"):
        return None, True
    if kind == "openai":
        resolved_url = (
            base_url
            or os.environ.get("PIXELCRITIC_BASE_URL")
            or "http://localhost:8000/v1"
        )
        resolved_model = model or os.environ.get("PIXELCRITIC_MODEL") or "pixelcritic-4b"
        return (
            OpenAICompatBackend(
                base_url=resolved_url,
                model_id=resolved_model,
                runtime_label="openai-compat",
            ),
            False,
        )
    if kind == "ollama":
        resolved_url = _normalize_ollama_base_url(base_url)
        resolved_model = model or os.environ.get("PIXELCRITIC_MODEL") or "pixelcritic"
        return (
            OpenAICompatBackend(
                base_url=resolved_url,
                model_id=resolved_model,
                runtime_label="ollama",
                api_key_env=None,
            ),
            False,
        )
    if kind == "hf":
        resolved_model = model or "Qwen/Qwen3.5-4B"
        return (
            HuggingFaceVLMBackend(
                model_id=resolved_model,
                lora_adapter_path=lora,
            ),
            False,
        )
    raise ValueError(
        f"Unsupported backend {backend_name!r}; expected deterministic, oracle, openai, hf, or ollama"
    )


def _parse_mode_arg(raw_mode: str) -> AuditMode:
    upper = raw_mode.strip().upper()
    if upper not in ("FAST", "GROUNDED"):
        raise argparse.ArgumentTypeError(f"Invalid mode {raw_mode!r}; expected fast or grounded")
    return upper  # type: ignore[return-value]


def _should_fail_audit(verdict: str, fail_on: str) -> bool:
    policy = fail_on.strip().lower()
    if policy == "none":
        return False
    if policy == "broken":
        return _VERDICT_ORDER.get(verdict, 3) >= _VERDICT_ORDER["broken"]
    if policy == "needs_polish":
        return _VERDICT_ORDER.get(verdict, 3) >= _VERDICT_ORDER["needs_polish"]
    raise ValueError(f"Unsupported --fail-on value {fail_on!r}")


def _format_human_audit_report(result: AuditRunResult) -> str:
    lines: list[str] = []
    verdict_badge = result.verdict.upper()
    lines.append(f"PixelCritic Audit [{verdict_badge}] - {result.target}")

    if result.scores:
        lines.append(
            "Scores: "
            f"visual_craft={result.scores.get('visual_craft', 0.0):.1f}/10 | "
            f"usability_a11y={result.scores.get('usability_a11y', 0.0):.1f}/10 | "
            f"anti_slop={result.scores.get('anti_slop', 0.0):.1f}/10"
        )

    for rep in result.reports:
        lines.append(
            f"\nViewport: {rep.viewport} ({rep.width}x{rep.height}) | "
            f"verdict={rep.verdict} | defects={len(rep.defects)} | "
            f"dom={rep.dom_bytes}B | render={rep.render_ms:.0f}ms | infer={rep.inference_ms:.0f}ms"
        )
        if not rep.parse_ok and rep.parse_error:
            lines.append(f"  [parse_error] {rep.parse_error}")
        for defect in rep.defects:
            bbox = list(defect.bbox_1000)
            lines.append(
                f"  - {defect.id} [{defect.severity}] {defect.category} "
                f"bbox={bbox} selector={defect.selector}"
            )
            lines.append(f"    {defect.explanation}")
        if rep.non_css_defects:
            lines.append(f"  Non-CSS Asset/Markup Issues ({len(rep.non_css_defects)}):")
            for nc in rep.non_css_defects:
                lines.append(
                    f"    - [{nc.get('fix_type', 'asset_or_markup')}] {nc.get('selector', '')}: "
                    f"{nc.get('reason', '')}"
                )
        if rep.rejected_hallucinations:
            lines.append(
                f"  Grounded Filter Rejected ({len(rep.rejected_hallucinations)} hallucinated claim(s)):"
            )
            for h in rep.rejected_hallucinations:
                lines.append(
                    f"    - [{h.get('reason_code', 'ungrounded')}] {h.get('message', '')}"
                )
        if rep.verification is not None:
            v = rep.verification
            status = "PASS" if (v["passed"] and v["anti_hack"]["passed"]) else "FAIL"
            lines.append(
                f"  Playwright Verify: {status} "
                f"(fixed={v['fixed_count']}/{v['total_before']}, "
                f"remaining_css={v.get('remaining_css_count', v['remaining_count'])}, "
                f"non_css={v.get('non_css_count', 0)}, "
                f"full_css_fixed={v.get('full_css_fixed', v['full_page_fixed'])}, "
                f"full_page_fixed={v['full_page_fixed']}, "
                f"anti_hack={v['anti_hack']['passed']}, "
                f"force_important={v.get('force_important', False)}, "
                f"verify={v['verify_ms']:.1f}ms)"
            )
            if v["anti_hack"]["violations"]:
                lines.append("    Anti-hack violations: " + "; ".join(v["anti_hack"]["violations"]))
        if rep.before_annotated_path:
            lines.append(f"  Annotated before: {rep.before_annotated_path}")
        if rep.after_fixed_path:
            lines.append(f"  Verified after:   {rep.after_fixed_path}")

    if result.source_locations:
        lines.append("\nMapped Source Locations:")
        for sel, locs in result.source_locations.items():
            for loc in locs[:3]:
                lines.append(
                    f"  - {sel} -> {loc['file']}:{loc['line']} ({loc['snippet'].strip()})"
                )

    if result.baseline_diff is not None:
        bd = result.baseline_diff
        pr_status = "PASS (0 new regressions)" if bd["new_count"] == 0 else f"FAIL ({bd['new_count']} new regression(s))"
        lines.append(
            f"\nPR Baseline Diff: {pr_status} "
            f"[existing={bd['existing_count']}, fixed={bd['fixed_count']}, ignored={bd['ignored_count']}]"
        )
        for nd in bd["new_defects"][:10]:
            lines.append(
                f"  + NEW [{nd.get('severity', 'major')}] {nd.get('category', '')} "
                f"({nd.get('viewport', '')}) {nd.get('selector', '')}"
            )

    if result.css_diff:
        lines.append("\nSuggested CSS Patch:")
        lines.append(result.css_diff)

    if result.report_path:
        lines.append(f"\nReport saved: {result.report_path}")

    return "\n".join(lines) + "\n"


def _load_css_json_arg(raw_arg: str) -> Any:
    candidate = Path(raw_arg)
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(raw_arg)


def _cmd_audit(args: argparse.Namespace) -> int:
    backend, use_oracle = _resolve_backend(
        backend_name=args.backend,
        model=args.model,
        base_url=args.base_url,
        lora=args.lora,
    )
    viewports = ("desktop", "mobile") if args.viewport == "both" else (args.viewport,)
    result = audit_target(
        args.target,
        viewports=viewports,
        mode=args.mode,
        backend=backend,
        use_oracle_fallback=use_oracle,
        verify_fix=bool(args.verify_fix),
        annotate_dir=args.annotate,
        allow_network=bool(args.allow_network),
        timeout_ms=int(args.timeout_ms),
        repo_root=args.repo,
        baseline_path=args.baseline,
        save_baseline_path=args.save_baseline,
        include_taste=bool(args.include_taste),
    )

    if args.json:
        sys.stdout.write(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(_format_human_audit_report(result))

    if result.verdict == "error":
        return 2

    if result.baseline_diff is not None:
        return 2 if int(result.baseline_diff.get("new_count", 0)) > 0 else 0

    return 2 if _should_fail_audit(result.verdict, args.fail_on) else 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from pixelcritic.bench import evaluate as bench_evaluate

    forwarded: list[str] = [
        "--manifest",
        str(args.manifest),
        "--predictions",
        str(args.predictions),
        "--mode",
        args.mode,
        "--runtime-label",
        args.runtime_label,
        "--workers",
        str(args.workers),
    ]
    if args.out is not None:
        forwarded.extend(["--out", str(args.out)])
    if args.markdown_out is not None:
        forwarded.extend(["--markdown-out", str(args.markdown_out)])
    if args.cases_out is not None:
        forwarded.extend(["--cases-out", str(args.cases_out)])
    if args.model_id is not None:
        forwarded.extend(["--model-id", str(args.model_id)])
    if args.no_playwright:
        forwarded.append("--no-playwright")
    if args.verify_hashes:
        forwarded.append("--verify-hashes")

    return int(bench_evaluate.main(forwarded))


def _cmd_prune(args: argparse.Namespace) -> int:
    _, compact_json = prune_target_dom(
        args.target,
        viewport=args.viewport,
        drop_flags=bool(args.drop_flags),
        max_bytes=int(args.max_bytes),
        allow_network=bool(args.allow_network),
        timeout_ms=int(args.timeout_ms),
    )
    sys.stdout.write(compact_json + "\n")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    raw_payload = _load_css_json_arg(args.css_json)
    result = verify_target_css_patches(
        args.target,
        raw_payload,
        viewport=args.viewport,
        allow_network=bool(args.allow_network),
        timeout_ms=int(args.timeout_ms),
    )
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0 if (result["passed"] and result["anti_hack"]["passed"]) else 2


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from pixelcritic.mcp_server import run_stdio

    run_stdio()
    return 0


def _should_fail_fuzz(summary: Any, fail_on: str) -> bool:
    policy = fail_on.strip().lower()
    if policy == "none":
        return False
    if policy == "critical":
        return int(summary.critical_count) > 0
    if policy == "major":
        return (int(summary.critical_count) + int(summary.major_count)) > 0
    if policy == "any":
        return len(summary.findings) > 0
    raise ValueError(f"Unsupported --fail-on value {fail_on!r}")


def _format_human_fuzz_report(summary: Any) -> str:
    lines: list[str] = [
        f"PixelCritic Fuzz [{len(summary.findings)} EXPLOITED] - {summary.target}",
        f"Seed: {summary.seed} | States: {summary.states_explored} | "
        f"Entry Points: {summary.entry_points_discovered} | Actions: {summary.actions_executed} | "
        f"Time: {summary.duration_ms / 1000.0:.2f}s",
        f"Severity: critical={summary.critical_count} | major={summary.major_count} | minor={summary.minor_count}",
    ]
    for f in summary.findings:
        vis = f"/{f.visual_category}" if f.visual_category else ""
        lines.append(
            f"\n- {f.finding_id} [{f.severity.upper()}] {f.category}{vis} "
            f"(vector={f.vector}, viewport={f.viewport}, hits={f.occurrence_count})"
        )
        lines.append(f"  {f.title}")
        if f.selector:
            lines.append(f"  Selector: {f.selector}")
        steps_used = f.minimal_steps or f.steps
        if steps_used:
            step_desc = " -> ".join(
                f"{s.kind}({s.selector or s.value})" for s in steps_used[:6]
            )
            lines.append(f"  Minimal steps: {step_desc}")
        if f.repro_py_path:
            lines.append(f"  Repro (Py): {f.repro_py_path}")
        if f.repro_ts_path:
            lines.append(f"  Repro (TS): {f.repro_ts_path}")
    if summary.report_html_path:
        lines.append(f"\nVisual Bug Reel: {summary.report_html_path}")
    if summary.summary_md_path:
        lines.append(f"Agent Brief:     {summary.summary_md_path}")
    return "\n".join(lines) + "\n"


def _cmd_fuzz(args: argparse.Namespace) -> int:
    from pixelcritic.fuzzer.runner import fuzz_target

    vp_list = [v.strip() for v in str(args.viewports).split(",") if v.strip()]
    vec_list = [v.strip() for v in str(args.vectors).split(",") if v.strip()]
    summary = fuzz_target(
        args.target,
        seed=int(args.seed),
        viewports=vp_list,
        vectors=vec_list,
        max_states=int(args.max_states),
        max_actions=int(args.max_actions),
        max_depth=int(args.max_depth),
        max_inputs_per_field=int(args.max_inputs_per_field),
        time_budget_s=float(args.time_budget),
        timeout_ms=int(args.timeout_ms),
        safe_mode=not bool(args.allow_mutations),
        allow_mutations=bool(args.allow_mutations),
        allow_external_host=bool(args.allow_external_host),
        allow_network=bool(args.allow_network),
        storage_state_path=str(args.storage_state) if args.storage_state else None,
        minimize_repros=not bool(args.no_minimize),
        verify_repros=not bool(args.no_verify_repros),
        out_dir=args.out,
        repo_root=args.repo,
        include_taste=bool(args.include_taste),
    )
    if args.json:
        sys.stdout.write(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(_format_human_fuzz_report(summary))
    return 2 if _should_fail_fuzz(summary, args.fail_on) else 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level PixelCritic CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pixelcritic",
        description="PixelCritic local visual QA, Playwright CSS patch verifier, and benchmark CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. audit
    p_audit = subparsers.add_parser(
        "audit",
        help="Run a visual audit on a URL or local HTML file with optional Playwright fix verification.",
    )
    p_audit.add_argument("target", help="HTTP(S) URL or local HTML file path to audit")
    p_audit.add_argument(
        "--viewport",
        choices=("desktop", "mobile", "both"),
        default="both",
        help="Viewport(s) to audit (default: both)",
    )
    p_audit.add_argument(
        "--mode",
        type=_parse_mode_arg,
        default="FAST",
        help="Audit output mode: fast or grounded (default: fast)",
    )
    p_audit.add_argument(
        "--backend",
        choices=("deterministic", "oracle", "openai", "hf", "ollama"),
        default="deterministic",
        help="Inference backend (default: deterministic sub-second browser engine; openai/ollama/hf for VLM)",
    )
    p_audit.add_argument("--model", default=None, help="Model ID for openai/ollama/hf backends")
    p_audit.add_argument("--base-url", default=None, help="Base URL for openai or ollama server")
    p_audit.add_argument("--lora", default=None, help="Optional LoRA adapter path for hf backend")
    p_audit.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional local repository root to map selectors to source file:line snippets",
    )
    p_audit.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Compare against a saved baseline JSON and fail (exit 2) only on NEW PR regressions",
    )
    p_audit.add_argument(
        "--save-baseline",
        type=Path,
        default=None,
        help="Save all detected defects to a versioned baseline JSON for future PR regression diffs",
    )
    p_audit.add_argument(
        "--include-taste",
        action="store_true",
        help="Treat subjective taste/anti-slop findings as blocking in --baseline PR diff mode",
    )
    p_audit.add_argument(
        "--verify-fix",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Verify suggested CSS patches live in Playwright with anti-hack guards",
    )
    p_audit.add_argument(
        "--annotate",
        type=Path,
        default=None,
        help="Output directory to write annotated before/after PNGs and report.json",
    )
    p_audit.add_argument(
        "--fail-on",
        choices=("broken", "needs_polish", "none"),
        default="none",
        help="Return exit code 2 when verdict meets or exceeds this threshold (default: none)",
    )
    p_audit.add_argument(
        "--json",
        action="store_true",
        help="Emit strict JSON report to stdout",
    )
    p_audit.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow external network requests when auditing local HTML files",
    )
    p_audit.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Playwright navigation/render timeout in milliseconds (default: 15000)",
    )
    p_audit.set_defaults(func=_cmd_audit)

    # 2. bench
    p_bench = subparsers.add_parser(
        "bench",
        help="Evaluate saved predictions against a PixelCritic-Bench manifest.",
    )
    p_bench.add_argument(
        "--manifest",
        type=Path,
        default=Path("bench/v1/manifest.json"),
        help="Path to benchmark manifest.json (default: bench/v1/manifest.json)",
    )
    p_bench.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Path to predictions JSONL file",
    )
    p_bench.add_argument("--out", type=Path, default=None, help="Output path for JSON EvalSummary")
    p_bench.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Output path for Markdown leaderboard table",
    )
    p_bench.add_argument(
        "--cases-out",
        type=Path,
        default=None,
        help="Optional output path for per-case JSONL breakdown",
    )
    p_bench.add_argument(
        "--mode",
        type=_parse_mode_arg,
        default="FAST",
        help="Evaluation parsing mode: fast or grounded (default: fast)",
    )
    p_bench.add_argument("--model-id", default=None, help="Override model ID label")
    p_bench.add_argument(
        "--runtime-label",
        default="replay-jsonl",
        help="Runtime label shown in leaderboard table",
    )
    p_bench.add_argument(
        "--no-playwright",
        action="store_true",
        help="Skip live Playwright CSS patch verification",
    )
    p_bench.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of persistent Chromium workers for benchmark verification",
    )
    p_bench.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify SHA-256 digests recorded in manifest.json before scoring",
    )
    p_bench.set_defaults(func=_cmd_bench)

    # 3. prune
    p_prune = subparsers.add_parser(
        "prune",
        help="Extract a deterministic <=2KB pruned DOM & computed-style JSON summary.",
    )
    p_prune.add_argument("target", help="HTTP(S) URL or local HTML file path")
    p_prune.add_argument(
        "--viewport",
        choices=("desktop", "mobile"),
        default="desktop",
        help="Viewport kind to extract (default: desktop)",
    )
    p_prune.add_argument(
        "--drop-flags",
        action="store_true",
        help="Omit heuristic anomaly flag tags ('f') from pruned element entries",
    )
    p_prune.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_DOM_BYTES,
        help=f"Maximum UTF-8 byte budget (default: {MAX_DOM_BYTES})",
    )
    p_prune.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow external network requests when pruning local HTML files",
    )
    p_prune.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Playwright timeout in milliseconds (default: 15000)",
    )
    p_prune.set_defaults(func=_cmd_prune)

    # 4. verify
    p_verify = subparsers.add_parser(
        "verify",
        help="Verify CSS patches live in Playwright with anti-reward-hacking invariants.",
    )
    p_verify.add_argument("target", help="HTTP(S) URL or local HTML file path")
    p_verify.add_argument(
        "--css-json",
        required=True,
        help="Path to JSON file or inline JSON containing CSSPatch object(s) or PixelCritic output",
    )
    p_verify.add_argument(
        "--viewport",
        choices=("desktop", "mobile"),
        default="desktop",
        help="Viewport kind to verify (default: desktop)",
    )
    p_verify.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow external network requests when verifying local HTML files",
    )
    p_verify.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Playwright timeout in milliseconds (default: 15000)",
    )
    p_verify.set_defaults(func=_cmd_verify)

    # 5. fuzz
    p_fuzz = subparsers.add_parser(
        "fuzz",
        help="Autonomously discover entry points, fuzz inputs/states/API/viewports, and export Playwright repros.",
    )
    p_fuzz.add_argument("target", help="HTTP(S) URL or local HTML file path to fuzz")
    p_fuzz.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)")
    p_fuzz.add_argument(
        "--viewports",
        default="desktop,mobile",
        help="Comma-separated viewports: desktop,mobile,tablet,se or both/all (default: desktop,mobile)",
    )
    p_fuzz.add_argument(
        "--vectors",
        default="all",
        help="Comma-separated attack vectors: all or states,inputs,dirty_data,viewports,chaos,a11y",
    )
    p_fuzz.add_argument("--max-states", type=int, default=16, help="Maximum unique UI states to explore")
    p_fuzz.add_argument("--max-actions", type=int, default=60, help="Maximum click/explore actions")
    p_fuzz.add_argument("--max-depth", type=int, default=3, help="Maximum multi-step BFS depth (default: 3)")
    p_fuzz.add_argument("--max-inputs-per-field", type=int, default=4, help="Adversarial payloads per input")
    p_fuzz.add_argument("--time-budget", type=float, default=45.0, help="Max fuzzing time budget in seconds")
    p_fuzz.add_argument("--timeout-ms", type=int, default=12000, help="Per-navigation timeout in ms")
    p_fuzz.add_argument("--storage-state", type=Path, default=None, help="Playwright storage_state JSON for authenticated sessions")
    p_fuzz.add_argument("--out", type=Path, default=None, help="Output directory for bug reel, screenshots, and Playwright repros")
    p_fuzz.add_argument("--repo", type=Path, default=None, help="Optional repo root for candidate source file:line mapping")
    p_fuzz.add_argument(
        "--fail-on",
        choices=("critical", "major", "any", "none"),
        default="none",
        help="Return exit code 2 when findings meet threshold (default: none)",
    )
    p_fuzz.add_argument("--allow-mutations", action="store_true", help="Allow clicking destructive/mutating controls")
    p_fuzz.add_argument("--allow-external-host", action="store_true", help="Explicitly authorize mutating fuzzing on non-localhost hosts")
    p_fuzz.add_argument("--allow-network", action="store_true", help="Allow network requests for local HTML files")
    p_fuzz.add_argument("--no-minimize", action="store_true", help="Skip delta-debug trace minimization")
    p_fuzz.add_argument("--no-verify-repros", action="store_true", help="Skip fresh-context replay verification")
    p_fuzz.add_argument("--include-taste", action="store_true", help="Include subjective anti-slop defects")
    p_fuzz.add_argument("--json", action="store_true", help="Emit strict JSON report to stdout")
    p_fuzz.set_defaults(func=_cmd_fuzz)

    # 6. mcp
    p_mcp = subparsers.add_parser(
        "mcp",
        help="Launch the PixelCritic MCP server over stdio.",
    )
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the PixelCritic CLI (returns 0 on pass, 2 on threshold/verify fail, 1 on error)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        sys.stderr.write(f"pixelcritic error: {exc}\n")
        return 1


__all__ = [
    "build_parser",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
