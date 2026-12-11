"""Cluster-bootstrap SE and p values, checked against the released CSV."""
import argparse, csv, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from _common import ROOT, run, need_outputs, has_test

JOBS = ["confirm", "v2", "mask", "p2c2", "p2c4", "p2rx", "p2bc", "p3pull", "probe", "calrob", "cpu_checks"]
TEST_JOBS = ["p4test", "p4test_pullseed", "noleak", "rescore"]
REF = ROOT / "outputs/se_pvalues/bootstrap_se_pvalues.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--raw", default=str(ROOT / "outputs/se_pvalues/raw"), help="cache of bootstrap draws")
a = ap.parse_args()
need_outputs()
full = has_test() and any((ROOT / "outputs/evaluator_robustness").glob("prompt_probs_*.jsonl"))
jobs = JOBS + (TEST_JOBS if full else [])
with ThreadPoolExecutor(a.jobs) as ex:
    for out in ex.map(lambda j: run(["src/stats/run_all.py", j], env={"SE_RAW": a.raw}, quiet=True), jobs):
        print(out.strip().splitlines()[-1][:100])

with tempfile.TemporaryDirectory() as tmp:
    run(["src/stats/build.py"], env={"SE_RAW": a.raw, "SE_OUT": tmp})
    new = (Path(tmp) / "bootstrap_se_pvalues.csv").read_text().splitlines()
    ref = REF.read_text().splitlines()
    src = next(i for i, k in enumerate(next(csv.reader(ref[:1]))) if k == "source")
    kept = [ref[0]] + [l for l in ref[1:] if next(csv.reader([l]))[src].split(":")[0] in jobs]
    same = new == kept
    print(f"{len(new) - 1} of {len(ref) - 1} rows recomputed: {'identical' if same else 'DIFFERENT'}")
sys.exit(0 if same else 1)
