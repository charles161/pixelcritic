"""Tests for the deterministic Apache-2.0 repository hygiene scanner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HYGIENE_SCRIPT = REPO_ROOT / "scripts" / "hygiene_check.py"


def _write_apache_license(root: Path) -> None:
    (root / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\n",
        encoding="utf-8",
    )


def _run_scanner(target_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HYGIENE_SCRIPT), str(target_dir)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_clean_repo_passes_hygiene_check(tmp_path: Path) -> None:
    _write_apache_license(tmp_path)
    (tmp_path / "app.py").write_text('print("hello pixelcritic")\n', encoding="utf-8")

    proc = _run_scanner(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_detects_hardcoded_personal_paths(tmp_path: Path) -> None:
    _write_apache_license(tmp_path)
    personal_linux = "/" + "home" + "/" + "alice/projects/demo"
    personal_macos = "/" + "Users" + "/" + "bob/Documents/secret.txt"
    (tmp_path / "bad_paths.py").write_text(
        f'PATH_A = "{personal_linux}"\nPATH_B = "{personal_macos}"\n',
        encoding="utf-8",
    )

    proc = _run_scanner(tmp_path)
    assert proc.returncode == 1
    combined = proc.stdout + proc.stderr
    assert "bad_paths.py:1:" in combined
    assert "bad_paths.py:2:" in combined


def test_detects_secret_patterns(tmp_path: Path) -> None:
    _write_apache_license(tmp_path)
    fake_google = "AIza" + "SyA1234567890abcdefghijklmno"
    fake_openai = "sk-" + "proj-" + "1234567890abcdefghijklmnop"
    fake_slack = "xoxb" + "-1234567890-abcdef123456"
    fake_gh = "ghp" + "_1234567890abcdefghijklmnop1234"
    fake_pem = "-----BEGIN " + "PRIVATE KEY-----"
    (tmp_path / "secrets.txt").write_text(
        f"{fake_google}\n{fake_openai}\n{fake_slack}\n{fake_gh}\n{fake_pem}\n",
        encoding="utf-8",
    )

    proc = _run_scanner(tmp_path)
    assert proc.returncode == 1
    combined = proc.stdout + proc.stderr
    for line_no in range(1, 6):
        assert f"secrets.txt:{line_no}:" in combined


def test_fails_if_apache_license_missing(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")

    proc = _run_scanner(tmp_path)
    assert proc.returncode == 1
    assert "LICENSE" in (proc.stdout + proc.stderr)


def test_ignores_artifacts_and_pycache_dirs(tmp_path: Path) -> None:
    _write_apache_license(tmp_path)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "dump.txt").write_text("/" + "home" + "/" + "ignored/file\n", encoding="utf-8")

    proc = _run_scanner(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_pixelcritic_repo_itself_is_hygiene_clean() -> None:
    proc = _run_scanner(REPO_ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
