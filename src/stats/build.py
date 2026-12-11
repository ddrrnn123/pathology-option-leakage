"""Build bootstrap_se_pvalues.csv from the captured bootstrap distributions (outputs/se_pvalues/raw)."""
import csv, json, os, pickle
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("SE_RAW", ROOT / "outputs/se_pvalues/raw"))
OUT = Path(os.environ.get("SE_OUT", ROOT / "outputs/se_pvalues"))
B, MARGIN = 10_000, 0.05
NAME = {"d1": "UniToPatho-test", "d2": "SICAPv2-test", "d3": "SICAPv2-train", "n4": "LungHist700",
        "n1": "UniToPatho-train", "n5": "CRC-HGD", "n6": "Databiox"}

_cache = {}


def job(j):
    if j not in _cache:
        D = pickle.loads((RAW / f"{j}.pkl").read_bytes())
        js = {k: json.loads(v) for k, v in D["captured"].items() if k.endswith(".json")}
        _cache[j] = (js, D["registry"])
    return _cache[j]


def triple(j, path, file_hint=""):
    js, _ = job(j)
    docs = [v for k, v in js.items() if file_hint in k]
    assert len(docs) == 1, (j, list(js))
    x = docs[0]
    parts = path.strip("/").split("/")
    while parts:
        for n in range(1, len(parts) + 1):
            k = "/".join(parts[:n])
            if k in x:
                x, parts = x[k], parts[n:]
                break
        else:
            raise KeyError(path)
    return x


def draws_for(j, t):
    _, reg = job(j)
    hit = [r for r in reg if r["est"] == t[0] and r["lo"] == t[1] and r["hi"] == t[2]]
    assert hit, (j, t)
    d0 = hit[0]["draws"]
    assert all(h["draws"] == d0 for h in hit), (j, t, "ambiguous")
    return np.array(d0), hit[0]["seed"], hit[0]["n_clusters"]


def ci_at(d, level):
    a = 1 - level
    return d[int(a / 2 * B)], d[int((1 - a / 2) * B) - 1]


def pval(d, test):
    if test == "noninf":
        return (np.sum(d <= -MARGIN) + 1) / (B + 1)
    if test == "greater_than_0":
        return (np.sum(d <= 0) + 1) / (B + 1)
    return min(1.0, 2 * (min(np.sum(d <= 0), np.sum(d >= 0)) + 1) / (B + 1))


def r3(x):
    return float(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{r3(p):.3f}"


ROWS = []
SKIPPED = set()


def add(dataset, design, comparison, j, path, tests, file_hint="", negate=False, ref=None, note=""):
    if not (RAW / f"{j}.pkl").exists():
        SKIPPED.add(j)
        return None
    t = triple(j, path, file_hint)
    d, seed, ncl = draws_for(j, t)
    est = t[0]
    if negate:
        d, est = np.sort(-d), -est
    se = float(np.std(d, ddof=1))
    for test, thr in tests:
        level = 1 - 2 * thr if test in ("noninf", "greater_than_0") else 1 - thr
        lo, hi = ci_at(d, level)
        p = float(pval(d, test))
        if test == "noninf":
            dci = lo > -MARGIN
        elif test == "greater_than_0":
            dci = lo > 0
        else:
            dci = lo > 0 or hi < 0
        row = dict(dataset=dataset, design=design, comparison=comparison, test_type=test,
                   estimate=est, se=se, ci_level=round(level, 4), ci_lo=lo, ci_hi=hi, p=p, p_fmt=fmt_p(p),
                   threshold=thr, decision_p=p < thr, decision_ci=bool(dci), match=(p < thr) == bool(dci),
                   seed=seed, n_clusters="+".join(map(str, ncl)), source=f"{j}:{path}" + (" (negated)" if negate else ""),
                   est_3dp=r3(est), se_3dp=r3(se), ci_3dp=f"[{r3(lo):+.3f}, {r3(hi):+.3f}]", note=note)
        if ref is not None and abs(level - ref[3]) < 1e-9:
            row.update(paper_est=ref[0], paper_lo=ref[1], paper_hi=ref[2],
                       est_ok=r3(est) == ref[0], ci_dev=max(abs(r3(lo) - ref[1]), abs(r3(hi) - ref[2])))
        ROWS.append(row)
    return d


DEV4, ALLDEV = ["d1", "d2", "d3", "n4"], ["d1", "d2", "d3", "n4", "n1"]
G0 = [("greater_than_0", 0.025)]
for s in ALLDEV:
    add(NAME[s], "option-aware agent", "option pull", "p3pull", f"/datasets/{s}/patho-r1-7b/pull", G0)
add("Dev pooled", "option-aware agent", "option pull", "p3pull", "/pooled/patho-r1-7b/pull", G0)
for s in ["n5", "n6"]:
    add(NAME[s], "option-aware agent", "option pull", "p4test_pullseed", f"/datasets/{s}/B_pull", G0,
        note="prereg test seed 20261111 (was 20261023)")
for s, k in [("unitopatho", "UniToPatho-test"), ("sicapv2", "SICAPv2-test")]:
    add(k, "pair-specific sub-questions", "option pull", "confirm", f"/{s}/patho-r1-7b/option_pull/FL", G0,
        note="confirmatory run")
    add(k, "pair-specific sub-questions", "sub-questions pull - agent pull", "confirm",
        f"/{s}/patho-r1-7b/H1_pull_B_minus_FL", [("two_sided", 0.05)], negate=True,
        note="confirmatory run (agent pull 0.091 / 0.036)")

T2 = [("two_sided", 0.05)]
for k, design in [("B", "option-aware agent"), ("A", "image-description agent"), ("FX-L", "fixed sub-questions"),
                  ("FX-L72", "fixed sub-questions (72B)"), ("BCxT", "direct classification without calibration")]:
    add("Dev pooled", design, f"calibrated direct - {design}", "noleak", f"/dev/pooled_D1-D4/diff/BCxT-cal-{k}", T2)
    tests = T2 + ([("noninf", 0.0125)] if k == "B" else [])
    add("Test pooled", design, f"calibrated direct - {design}", "noleak", f"/test/pooled_T1-T2/diff/BCxT-cal-{k}",
        tests, note="H1 cell" if k == "B" else "")

for k, design in [("BCxT-cal", "calibrated direct (H1)"), ("MEAN", "averaged prediction (H2)"),
                  ("BCxT", "direct, no calibration"), ("FX-L", "fixed sub-questions"),
                  ("FX-L72", "fixed sub-questions (72B)"), ("B_direct", "agent's own answer letter")]:
    for s in ["n5", "n6"]:
        tests = T2 + ([("noninf", 0.0125), ("two_sided", 0.025)] if (s == "n5" and k in ("BCxT-cal", "MEAN")) else [])
        add(NAME[s], design, f"{design} - agent", "p4test", f"/datasets/{s}/diff_vs_B/{k}", tests,
            note="CRC-HGD H1/H2 at 97.5% (caption)" if len(tests) > 1 else "")
    tests = T2 + ([("noninf", 0.0125), ("two_sided", 0.025)] if k in ("BCxT-cal", "MEAN") else [])
    add("Pooled", design, f"{design} - agent", "p4test", f"/pooled/{k}-B", tests)

for s in ALLDEV:
    add(NAME[s], "fixed sub-questions", "fixed sub-questions - agent", "p2rx", f"/datasets/{s}/diff/4B:FX-L-B", T2)
    add(NAME[s], "direct, no calibration", "direct, no calibration - agent", "p2bc", f"/datasets/{s}/diff/BCxT-B", T2)
add("Dev pooled", "fixed sub-questions", "fixed sub-questions - agent", "p2rx", "/pooled_informative/4B:FX-L-B", T2)
add("Dev pooled", "direct, no calibration", "direct, no calibration - agent", "p2bc",
    "/pooled_informative/BCxT-B", T2 + [("noninf", 0.025)])

for s in ALLDEV:
    add(NAME[s], "fixed sub-questions (72B)", "fixed sub-questions - agent (72B)", "p2rx",
        f"/datasets/{s}/diff/72B:FX-L-B", T2)
    add(NAME[s], "fixed sub-questions", "change in gap (72B - 4B)", "p2rx", f"/datasets/{s}/diff/dGap FX-L", T2)
add("Dev pooled", "fixed sub-questions (72B)", "fixed sub-questions - agent (72B)", "p2rx",
    "/pooled_informative/72B:FX-L-B", T2)
add("Dev pooled", "fixed sub-questions", "change in gap (72B - 4B)", "p2rx", "/pooled_informative/dGap FX-L", T2)

for s in ["d3", "d2", "d1"]:
    for g, lab in [("gap_strip", "gap stripped"), ("gap_mask", "gap masked")]:
        add(NAME[s], "option-aware agent", lab, "mask", f"/{s}/patho-r1-7b/arms/B/{g}", T2)

PROBES = [("probe", "gray128", "Grey 128 (used)"), ("probe", "gray64", "Grey 64"), ("probe", "gray192", "Grey 192"),
          ("probe", "black", "Black"), ("probe", "white", "White"), ("probe", "nullimg", "No image")] + \
         [("calrob", f"noise_s{i}", f"Noise seed {i}") for i in range(5)] + \
         [("calrob", "noise_mean", "Noise (mean of 5)"), ("calrob", "dsmean", "Dataset mean (blurred)")]
for j, pr, lab in PROBES:
    hint = "summary.json" if j == "calrob" else ""
    add("Dev pooled", lab, "calibrated (probe prior) - agent", j, f"/pooled/cal_{pr}", [("noninf", 0.025)],
        file_hint=hint)
    for s in ALLDEV:
        add(NAME[s], lab, "calibrated (probe prior) - agent", j, f"/datasets/{s}/diff/cal_{pr}", T2,
            file_hint=hint)

add("SICAPv2-train", "guideline-based sub-questions", "guideline sub-questions - agent", "v2",
    "/d3/patho-r1-7b/H3p_acc/FX-G_minus_B", T2, ref=(-0.176, -0.253, -0.091, 0.95))
add("Dev pooled", "OLMo-2-7B evaluator", "option pull", "rescore", "/pooled/olmo2_pull", G0,
    file_hint="summary.json", ref=(0.063, 0.054, 0.071, 0.95), note="post hoc; replication rule")
add("Dev pooled", "Qwen3-4B evaluator (re-scored)", "option pull", "rescore", "/pooled/qwen3-4b_pull", G0,
    file_hint="summary.json", ref=(0.057, 0.045, 0.069, 0.95), note="post hoc")
for s in DEV4 + ["n5", "n6"]:
    add(NAME[s], "OLMo-2-7B evaluator", "option pull", "rescore", f"/sets/{s}/olmo2_pull", G0,
        file_hint="summary.json", note="post hoc; per-set seed 20261023 as in RULE.md",
        ref={"n5": (0.003, -0.007, 0.013, 0.95)}.get(s))
add("Dev pooled", "combined description (candidate 2)", "variant - fixed sub-questions", "p2c2",
    "/pooled_informative/FXA-FX-L", G0, ref=(-0.023, -0.060, 0.018, 0.95))
add("Dev pooled", "five sampled answers (candidate 4)", "variant - fixed sub-questions", "p2c4",
    "/pooled_informative/FX-LxK-FX-L", G0, ref=(0.003, -0.028, 0.032, 0.95))
add("Dev pooled", "calibrated direct, log-prob averaging", "variant - agent", "cpu_checks", "/pooled/logavg",
    T2, file_hint="logavg.json", ref=(0.087, 0.058, 0.118, 0.95))


def stored_rounding_check(r):
    flags = []
    for k in ("estimate", "ci_lo", "ci_hi"):
        x = r[k]
        if r3(x) != r3(round(x, 4)):
            flags.append(k)
    return flags


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["dataset", "design", "comparison", "test_type", "estimate", "se", "ci_level", "ci_lo", "ci_hi",
            "p", "p_fmt", "threshold", "decision_p", "decision_ci", "match", "est_3dp", "se_3dp", "ci_3dp", "seed",
            "n_clusters", "source", "note", "paper_est", "paper_lo", "paper_hi", "est_ok", "ci_dev", "double_rounding"]
    for r in ROWS:
        r["double_rounding"] = ",".join(stored_rounding_check(r)) if r["source"].split(":")[0] in (
            "confirm", "v2", "mask", "p2c2") else ""
    with open(OUT / "bootstrap_se_pvalues.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in ROWS:
            w.writerow(r)
    skipped = f" (skipped, no outputs: {', '.join(sorted(SKIPPED))})" if SKIPPED else ""
    print(f"wrote {len(ROWS)} rows to {OUT / 'bootstrap_se_pvalues.csv'}{skipped}")


if __name__ == "__main__":
    main()
