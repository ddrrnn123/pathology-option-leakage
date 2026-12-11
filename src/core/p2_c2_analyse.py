"""Combined-description analysis (prereg_20261109_phase2_dev §3, §5)."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_analyse import p_truth
from p2_c2_run import SRC, PERCEIVER

BOOT, SEED = 10000, 20261109
ARMS = ["B", "A", "FX-L", "FXA", "FXA-r"]
INFORMATIVE = ["d1", "d2", "d3", "n4"]
DIFFS = [("FXA", "B"), ("FXA", "FX-L"), ("FXA", "A"), ("FXA-r", "FXA"), ("FX-L", "B")]
DELTA = 0.05


def load(path):
    return [json.loads(l) for l in open(path)]


def check(ds, recs):
    stored = {(r["id"], r["arm"], r["pair"]): r["pA"] for r in load(SRC[ds] / f"decisions_{PERCEIVER}.jsonl")
              if r["cond"] == "real"}
    bad, n = [], 0
    for r in recs:
        if r["arm"] in ("B", "A", "FX-L"):
            k = (r["id"], r["arm"], r["pair"])
            n += 1
            if k not in stored or abs(stored[k] - r["pA"]) >= 1e-6:
                bad.append(k)
    ev = defaultdict(set)
    for r in recs:
        if r["arm"] != "B":
            ev[(r["id"], r["arm"])].add(r["ev_sha"])
    varying = [k for k, v in ev.items() if len(v) != 1]
    return dict(recomputed=n, mismatched=len(bad), mismatch_examples=bad[:5], evidence_varies_by_pair=len(varying))


def per_image(recs):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    slide_of = {}
    for r in recs:
        if r["kind"] != "truth":
            continue
        slide_of[r["id"]] = r["slide"]
        by[r["arm"]][r["id"]][frozenset(r["pair"].split("|"))].append(p_truth(r, r["cls"]))
    acc = {arm: {i: mean(float(mean(v) > 0.5) for v in pairs.values()) for i, pairs in imgs.items()}
           for arm, imgs in by.items()}
    return acc, slide_of


def clusters(acc, slide_of, x, y):
    by = defaultdict(list)
    for i in acc[x]:
        by[slide_of[i]].append(acc[x][i] - acc[y][i])
    return [by[s] for s in sorted(by)]


def boot_ci(groups_per_ds):
    rng = random.Random(SEED)
    est = mean(mean(v for g in G for v in g) for G in groups_per_ds)
    bs = []
    for _ in range(BOOT):
        per = []
        for G in groups_per_ds:
            vals = [v for g in (rng.choice(G) for _ in G) for v in g]
            per.append(mean(vals))
        bs.append(mean(per))
    bs.sort()
    return [round(est, 4), round(bs[int(0.025 * BOOT)], 4), round(bs[int(0.975 * BOOT) - 1], 4)]


def main():
    run = Path(sys.argv[1])
    R, fail, groups = {"checks": {}, "datasets": {}, "pooled_informative": {}}, False, defaultdict(list)
    data = {}
    for ds in SRC:
        p = run / ds / f"decisions_{PERCEIVER}.jsonl"
        if not p.exists():
            print(f"{ds}: no output, skipped"); continue
        recs = load(p)
        c = check(ds, recs)
        R["checks"][ds] = c
        if c["mismatched"] or c["evidence_varies_by_pair"]:
            fail = True
        data[ds] = recs
    print(json.dumps(R["checks"], indent=1))
    if fail:
        print("CHECK FAILED: no numbers reported (prereg §5)")
        (run / "analysis.json").write_text(json.dumps(R, indent=1))
        return 1
    for ds, recs in data.items():
        acc, slide_of = per_image(recs)
        imgs = sorted(set.intersection(*(set(acc[a]) for a in ARMS)))
        acc = {a: {i: acc[a][i] for i in imgs} for a in ARMS}
        d = dict(n_images=len(imgs), n_clusters=len(set(slide_of[i] for i in imgs)),
                 informative=ds in INFORMATIVE, acc={a: round(mean(acc[a].values()), 4) for a in ARMS}, diff={})
        for x, y in DIFFS:
            G = clusters(acc, slide_of, x, y)
            d["diff"][f"{x}-{y}"] = boot_ci([G])
            if ds in INFORMATIVE:
                groups[f"{x}-{y}"].append(G)
        R["datasets"][ds] = d
        print(f"== {ds} ({'informative' if d['informative'] else 'UNINFORMATIVE'}) n={len(imgs)}  acc " +
              "  ".join(f"{a} {v:.3f}" for a, v in d["acc"].items()))
        for k, v in d["diff"].items():
            print(f"   {k:12s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if all(ds in data for ds in INFORMATIVE):
        for k, G in groups.items():
            R["pooled_informative"][k] = boot_ci(G)
        pf = R["pooled_informative"]
        R["carry_forward"] = pf["FXA-FX-L"][1] > 0
        R["dev_noninferior_delta005"] = pf["FXA-B"][1] > -DELTA
        print("== pooled informative (D1 D2 D3 N4)")
        for k, v in pf.items():
            print(f"   {k:12s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        print(f"carry forward (pooled FXA-FX-L lower > 0): {R['carry_forward']};  "
              f"dev non-inferior to B at delta 0.05: {R['dev_noninferior_delta005']}")
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
