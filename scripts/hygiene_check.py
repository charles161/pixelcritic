#!/usr/bin/env python3
"""Deterministic open-source repository hygiene scanner for PixelCritic.

Verifies:
1. Apache-2.0 LICENSE file is present at repository root.
2. Zero hardcoded local/personal filesystem paths.
3. Zero leaked API keys, tokens, or private key headers.

Exits 0 when clean, 1 with exact file:line diagnostics when violations are found.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRS = frozenset(
    {
        ".git",
        "artifacts",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "build",
        "dist",
        "node_modules",
    }
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".ico",
        ".pdf",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".parquet",
        ".arrow",
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".zip",
        ".gz",
        ".tar",
    }
)

SCAN_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "personal_path_unix",
        re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+(?:/|['\"\s,;:\)\]]|$)"),
        "Hardcoded local user home path detected",
    ),
    (
        "personal_path_windows",
        re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"),
        "Hardcoded Windows user path detected",
    ),
    (
        "secret_google_api_key",
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
        "Potential Google API key detected",
    ),
    (
        "secret_sk_key",
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
        "Potential API secret key (sk-*) detected",
    ),
    (
        "secret_slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        "Potential Slack token detected",
    ),
    (
        "secret_github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        "Potential GitHub token detected",
    ),
    (
        "secret_aws_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "Potential AWS access key detected",
    ),
    (
        "secret_hf_token",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        "Potential Hugging Face token detected",
    ),
    (
        "secret_private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "Private key PEM block detected",
    ),
)


@dataclass(frozen=True)
class HygieneViolation:
    """Single deterministic repository hygiene failure."""

    rel_path: str
    line_no: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.rel_path}:{self.line_no}: [{self.rule}] {self.message}"


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _check_license(root: Path) -> list[HygieneViolation]:
    license_path = root / "LICENSE"
    if not license_path.is_file():
        return [
            HygieneViolation(
                rel_path="LICENSE",
                line_no=1,
                rule="missing_apache_license",
                message="Apache-2.0 LICENSE file is missing from repository root",
            )
        ]
    content = license_path.read_text(encoding="utf-8", errors="replace")
    if "Apache License" not in content or "Version 2.0" not in content:
        return [
            HygieneViolation(
                rel_path="LICENSE",
                line_no=1,
                rule="invalid_apache_license",
                message="LICENSE file does not contain Apache License Version 2.0 header",
            )
        ]
    return []


def scan_repo(root: Path) -> tuple[int, list[HygieneViolation]]:
    """Scan a repository directory and return (files_scanned, violations)."""
    root = root.resolve()
    violations: list[HygieneViolation] = _check_license(root)
    files_scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            fpath = Path(dirpath) / filename
            if _is_binary_file(fpath):
                continue

            files_scanned += 1
            rel = fpath.relative_to(root).as_posix()
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                violations.append(
                    HygieneViolation(
                        rel_path=rel,
                        line_no=1,
                        rule="unreadable_file",
                        message=f"Could not read file: {exc}",
                    )
                )
                continue

            for line_no, line in enumerate(text.splitlines(), start=1):
                for rule_id, pattern, message in SCAN_RULES:
                    if pattern.search(line):
                        violations.append(
                            HygieneViolation(
                                rel_path=rel,
                                line_no=line_no,
                                rule=rule_id,
                                message=message,
                            )
                        )

    return files_scanned, violations


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) > 1:
        print("Usage: hygiene_check.py [repo_root]", file=sys.stderr)
        return 2
    root = Path(args[0]) if args else Path(__file__).resolve().parent.parent
    files_scanned, violations = scan_repo(root)

    if violations:
        for violation in violations:
            print(violation.format(), file=sys.stderr)
        print(
            f"FAILED: {len(violations)} hygiene violation(s) across {files_scanned} file(s)",
            file=sys.stderr,
        )
        return 1

    print(f"OK: {files_scanned} file(s) scanned, 0 hygiene violations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
