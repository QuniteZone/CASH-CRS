#!/usr/bin/env python
"""Check that the current interpreter matches the frozen paper environment.

Usage::

    PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
        experiences/4.Baseline_Comparison_Results/check_paper_environment.py

Exit code 0 only when the interpreter path, Python version, PYTHONNOUSERSITE,
and all pinned package versions match ``Config/environment.paper.json``.
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "Config" / "environment.paper.json"


def main() -> int:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors: list[str] = []

    expected = payload.get("python_executable", "")
    actual = os.path.realpath(sys.executable)
    if expected and os.path.realpath(expected) != actual:
        errors.append(f"interpreter: expected {expected}, got {actual}")

    expected_py = payload.get("python_version", "")
    actual_py = platform.python_version()
    if expected_py and expected_py != actual_py:
        errors.append(f"python version: expected {expected_py}, got {actual_py}")

    if payload.get("requires_python_no_user_site") and os.environ.get("PYTHONNOUSERSITE") != "1":
        errors.append("PYTHONNOUSERSITE is not 1; ~/.local site-packages can shadow the venv")

    for package, expected_version in sorted((payload.get("packages") or {}).items()):
        if not expected_version:
            continue
        try:
            actual_version = metadata.version(package)
        except metadata.PackageNotFoundError:
            errors.append(f"{package}: expected {expected_version}, not installed")
            continue
        if actual_version != expected_version:
            errors.append(f"{package}: expected {expected_version}, got {actual_version}")

    lock = payload.get("requirements_lock")
    if lock and not (ROOT / lock).is_file():
        errors.append(f"missing lock file: {lock}")

    print("Paper environment check")
    print(f"  interpreter: {actual}")
    print(f"  python:      {actual_py}")
    print(f"  lock:        {lock}")
    if errors:
        print("FAIL")
        for item in errors:
            print(f"  - {item}")
        return 1
    print("PASS: all pinned versions match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
