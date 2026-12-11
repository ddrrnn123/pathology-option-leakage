"""Helpers for the numbered scripts"""
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_RUN = ROOT / "outputs/runs/p4test_20261117T170804Z"


def run(args, env=None, quiet=False):
    e = dict(os.environ, PYTHONHASHSEED="0", **(env or {}))
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=e, text=True,
                       stdout=subprocess.PIPE if quiet else None, stderr=subprocess.STDOUT if quiet else None)
    if p.returncode:
        sys.exit(f"FAILED ({p.returncode}): {' '.join(map(str, args))}\n{p.stdout or ''}")
    return p.stdout


def has_test():
    return TEST_RUN.is_dir()


def need_outputs():
    if not any((ROOT / "outputs/runs").glob("*")):
        sys.exit("outputs/runs/ is empty: run `python scripts/download_outputs.py` first.")
