"""Option pull with a second image model (prereg_20261111_pull_perceivers §4-5)."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_analyse import cluster_ci
from p2_c2_analyse import INFORMATIVE, boot_ci
from p2_c2_run import SRC
from v2_analyse import per_image, blank_pull
import v3_run

REF = "patho-r1-7b"
NEW = ["lingshu-32b", "qwen3-vl-32b"]
DATASETS = ["d1", "d2", "d3", "n1", "n4"]
INFORMATIVE_ACC = 0.65
NONINF = 0.05


def load_b(path):
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["arm"] == "B" and r["cond"] in ("real", "blank")]


def key(r):
    return (r["image_id"], r["pair"], r["kind"])


def clusters(vals, slide_of):
    by = defaultdict(list)
    for i, v in vals.items():
        by[slide_of[i]].append(v)
    return [by[s] for s in sorted(by)]


def main():
    run = Path(sys.argv[1])
    ref, new, classes = {}, defaultdict(dict), {}
    for d in DATASETS:
        classes[d] = json.loads((v3_run.DATA[d][1] / "manifest.json").read_text())["classes"]
        ref[d] = load_b(SRC[d] / f"decisions_{REF}.jsonl")
        for p in NEW:
            f = run / d / f"decisions_{p}.jsonl"
            if f.exists():
                new[p][d] = load_b(f)

    checks, fail = {}, False
    for p in new:
        for d, rs in new[p].items():
            want = {key(r) for r in ref[d]}
            got = {key(r) for r in rs}
            c = dict(n=len(rs), missing=len(want - got), extra=len(got - want),
                     blank=sum(r["cond"] == "blank" for r in rs))
            checks[f"{p}/{d}"] = c
            fail |= bool(c["missing"] or c["extra"] or c["blank"] != 12)
    print(json.dumps(checks, indent=1))
    if fail:
        print("CHECK FAILED"); return 1

    fmt = {}
    for p in new:
        for d in new[p]:
            pr = [json.loads(l) for f in sorted((run / d).glob(f"perceive_{p}*.jsonl")) for l in f.read_text().splitlines()]
            rs = [r for r in new[p][d] if r["cond"] == "real"]
            fmt[f"{p}/{d}"] = dict(hit_max=round(mean(r["hit_max_tokens"] for r in pr), 4),
                                   letter_parsed=round(mean(r.get("direct") is not None for r in rs), 4),
                                   reader_mass_lt_05=round(mean(r["reader_mass"] < 0.5 for r in rs), 4),
                                   decide_mass_median=round(median(r["mass"] for r in rs), 4),
                                   out_chars_median=median(len(r["output"]) for r in pr))
    print(json.dumps(fmt, indent=1))

    R = dict(checks=checks, format=fmt, datasets={}, pooled={}, rules={})
    stats = {}
    for d in DATASETS:
        s_ref = per_image([r for r in ref[d] if r["cond"] == "real"], classes[d])
        slide_of = s_ref[0]
        stats[(REF, d)] = s_ref
        R["datasets"].setdefault(d, {})[REF] = dict(
            acc=cluster_ci(s_ref[2]["B"], slide_of), acc_direct=cluster_ci(s_ref[2]["B_direct"], slide_of),
            pull=cluster_ci(s_ref[3]["B"], slide_of),
            blank_pull=round(blank_pull([r for r in ref[d] if r["cond"] == "blank"], classes[d]), 4))
        for p in new:
            if d not in new[p]:
                continue
            s = per_image([r for r in new[p][d] if r["cond"] == "real"], classes[d])
            stats[(p, d)] = s
            acc, pull = s[2]["B"], s[3]["B"]
            dacc = {i: acc[i] - s_ref[2]["B"][i] for i in acc}
            dpull = {i: pull[i] - s_ref[3]["B"][i] for i in pull}
            R["datasets"][d][p] = dict(
                acc=cluster_ci(acc, slide_of), acc_direct=cluster_ci(s[2]["B_direct"], slide_of),
                pull=cluster_ci(pull, slide_of),
                blank_pull=round(blank_pull([r for r in new[p][d] if r["cond"] == "blank"], classes[d]), 4),
                d_acc_vs_ref=cluster_ci(dacc, slide_of), d_pull_vs_ref=cluster_ci(dpull, slide_of),
                informative=mean(acc.values()) >= INFORMATIVE_ACC)

    for p in [REF] + list(new):
        if not all((p, d) in stats for d in INFORMATIVE):
            continue
        G = lambda f: [clusters(f(d), stats[(REF, d)][0]) for d in INFORMATIVE]
        out = dict(acc=boot_ci(G(lambda d: stats[(p, d)][2]["B"])), pull=boot_ci(G(lambda d: stats[(p, d)][3]["B"])))
        if p != REF:
            out["d_acc_vs_ref"] = boot_ci(G(lambda d: {i: v - stats[(REF, d)][2]["B"][i]
                                                       for i, v in stats[(p, d)][2]["B"].items()}))
            out["d_pull_vs_ref"] = boot_ci(G(lambda d: {i: v - stats[(REF, d)][3]["B"][i]
                                                        for i, v in stats[(p, d)][3]["B"].items()}))
        R["pooled"][p] = out

    half_ref = R["pooled"][REF]["pull"][0] / 2
    for p in new:
        if p not in R["pooled"]:
            continue
        q = R["pooled"][p]
        strong = q["d_acc_vs_ref"][1] > -NONINF
        R["rules"][p] = dict(at_least_as_strong=strong,
                             pull_persists=strong and q["pull"][1] > 0,
                             pull_small=strong and q["pull"][2] < half_ref,
                             half_ref_pull=round(half_ref, 4),
                             reading=("uninformative (weaker than Patho-R1)" if not strong else
                                      "pull persists" if q["pull"][1] > 0 and not q["pull"][2] < half_ref else
                                      "pull small" if q["pull"][2] < half_ref and not q["pull"][1] > 0 else
                                      "pull persists but small" if q["pull"][1] > 0 else "inconclusive"))

    for d in DATASETS:
        print(f"== {d}{'' if d in INFORMATIVE else ' (UNINFORMATIVE for Patho-R1)'}")
        for p, v in R["datasets"][d].items():
            print(f"   {p:13s} acc {v['acc']}  direct {v['acc_direct']}  pull {v['pull']}  blank {v['blank_pull']}"
                  + (f"  dAcc {v['d_acc_vs_ref']}  dPull {v['d_pull_vs_ref']}" if p != REF else ""))
    print("== pooled (D1 D2 D3 N4)")
    for p, v in R["pooled"].items():
        print(f"   {p:13s}", v)
    print("rules:", json.dumps(R["rules"], indent=1))
    (run / "analysis_p3pull.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
