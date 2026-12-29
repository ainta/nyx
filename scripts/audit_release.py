#!/usr/bin/env python3
"""Automated hygiene, secret-leak, portability, and syntax audit for Nyx.

Checks every tracked/local file under the repository root for:
  1. Embedded private keys, cloud/API credential tokens, or SSH key material.
  2. Hardcoded user home paths (`/home/<user>`, `/Users/<user>`) or host-specific
     temporary staging paths (`/dev/shm/...`, `/workspace/...`) in code, scripts,
     patches, and documentation.
  3. Accidental cryptographic secret blobs, evaluation-key binaries, or weight files.
  4. Unexpected non-UTF8 binaries outside permitted publication assets (`paper/*.pdf`).
  5. Syntax checks: `bash -n` on all `.sh` files and `python3 -m py_compile` on all `.py` files.

Exits 0 if and only if ALL checks pass cleanly.
"""
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS_ALL = [
    ("private key block", re.compile(r"BEGIN (OPENSSH|RSA|EC|DSA|PGP) PRIVATE KEY")),
    ("credential token", re.compile(r"\b(ghp|gho|ghs|github_pat|sk-ant|sk-proj|AIza)[A-Za-z0-9_\-]{16,}\b")),
    ("hardcoded Unix home path", re.compile(r"/(home|Users)/[a-zA-Z0-9._-]+/")),
    ("hardcoded /workspace/ path", re.compile(r"/workspace/[a-zA-Z0-9._-]+")),
    ("hardcoded /dev/shm/ staging path", re.compile(r"/dev/shm/[a-zA-Z0-9._-]+")),
]

FORBIDDEN_FILENAMES = {
    "ak", "bk", "dj", "tk", "down.keys", "cj_cu7.keys", "ck_c2.bank",
    "id_rsa", "id_ed25519", "secret.bin",
}
SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache",
    ".mypy_cache", "build", "dist", "target", "node_modules", "work",
}
FORBIDDEN_SUFFIXES = {
    ".sk", ".pem", ".key", ".keys", ".bank", ".safetensors",
    ".f32", ".f64", ".c64", ".c128",
}
ALLOWED_BINARY_GLOBS = ("paper/*.pdf", "site/assets/*.png")


def is_allowed_binary(rel: Path) -> bool:
    rel_posix = rel.as_posix()
    return any(rel.match(pat) or rel_posix == pat for pat in ALLOWED_BINARY_GLOBS)


def main() -> None:
    failures = []
    checked_files = 0
    sh_files = []
    py_files = []

    for path in sorted(REPO_ROOT.rglob("*")):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts[:-1]):
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        checked_files += 1

        if path.name in FORBIDDEN_FILENAMES or path.suffix in FORBIDDEN_SUFFIXES:
            failures.append(f"[SECRET/BINARY FILE] {rel}")

        if path.suffix == ".sh":
            sh_files.append(path)
        elif path.suffix == ".py":
            py_files.append(path)

        if path.resolve() == Path(__file__).resolve():
            continue

        if is_allowed_binary(rel):
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            failures.append(f"[NON-UTF8 BINARY] {rel}")
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in FORBIDDEN_PATTERNS_ALL:
                if pat.search(line):
                    failures.append(f"[{label}] {rel}:{lineno}: {line.strip()[:120]}")

    for sh in sh_files:
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        if res.returncode != 0:
            failures.append(f"[BASH SYNTAX] {sh.relative_to(REPO_ROOT)}: {res.stderr.strip()}")

    with tempfile.TemporaryDirectory() as td:
        for i, py in enumerate(py_files):
            try:
                py_compile.compile(str(py), cfile=str(Path(td) / f"check_{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                failures.append(f"[PYTHON SYNTAX] {py.relative_to(REPO_ROOT)}: {e}")

    print(f"Audited {checked_files} files ({len(sh_files)} shell scripts, {len(py_files)} Python scripts).")
    if failures:
        print(f"AUDIT FAILED ({len(failures)} issues):")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("AUDIT PASSED: 0 secret leaks, 0 hardcoded host paths, 0 syntax errors.")


if __name__ == "__main__":
    main()
