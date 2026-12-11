"""Sampled-answers analysis (prereg_20261109_phase2_dev §4.2, §5)."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_analyse import p_truth
from p2_c2_run import SRC, PERCEIVER
from p2_c2_analyse import INFORMATIVE, DELTA, load, per_image, clusters, boot_ci
from p2_c4_run import K

ARMS = ["B", "FX-L", "FX-LxK"]
DIFFS = [("FX-LxK", "FX-L"), ("FX-LxK", "B"), ("FX-L", "B")]


def check(recs, src_ids):
    ev = defaultdict(set)
    per_k = defaultdict(dict)
    agg = {}
    for r in recs:
        ev[(r["id"], r["arm"])].add(r["ev_sha"])
        u = (r["id"], r["pair"])
        if r["arm"] == "FX-LxK":
            agg[u] = r["pA"]
        else:
            s = r["pA"] + r["pB"]
            per_k[u][r["arm"]] = r["pA"] / s if s > 0 else 0.5
    varying = [k for k, v in ev.items() if len(v) != 1]
    bad_mean = [u for u, m in agg.items() if len(per_k[u]) != K or abs(mean(per_k[u].values()) - m) >= 1e-9]
    missing = sorted(src_ids - {r["id"] for r in recs})
    return dict(evidence_varies_by_pair=len(varying), bad_mean=len(bad_mean), missing_images=len(missing),
                missing_examples=missing[:5])


def stability(recs):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in recs:
        if r["kind"] == "truth" and r["arm"].startswith("FX-L#"):
            by[r["id"]][frozenset(r["pair"].split("|"))][r["arm"]].append(p_truth(r, r["cls"]))
    out = {}
    for i, pairs in by.items():
        sh = []
        for ks in pairs.values():
            c = sum(mean(v) > 0.5 for v in ks.values())
            sh.append(max(c, len(ks) - c) / len(ks))
        out[i] = mean(sh)
    return out


def main():
    run = Path(sys.argv[1])
    R, fail, groups, data = {"checks": {}, "datasets": {}, "pooled_informative": {}}, False, defaultdict(list), {}
    for ds in SRC:
        p = run / ds / f"decisions_{PERCEIVER}.jsonl"
        if not p.exists():
            print(f"{ds}: no output, skipped"); continue
        recs = load(p)
        stored = [r for r in load(SRC[ds] / f"decisions_{PERCEIVER}.jsonl")
                  if r["cond"] == "real" and r["arm"] in ("B", "FX-L")]
        n_lim = len({r["id"] for r in recs})
        src_ids = {r["id"] for r in stored} if "--limit" not in sys.argv else {r["id"] for r in recs}
        c = check(recs, src_ids)
        c["n_images_c4"] = n_lim
        R["checks"][ds] = c
        if c["evidence_varies_by_pair"] or c["bad_mean"] or c["missing_images"]:
            fail = True
        data[ds] = (recs, stored)
    print(json.dumps(R["checks"], indent=1))
    if fail:
        print("CHECK FAILED: no numbers reported (prereg §5)")
        (run / "analysis.json").write_text(json.dumps(R, indent=1))
        return 1
    for ds, (recs, stored) in data.items():
        acc, slide_of = per_image(stored + [r for r in recs if r["arm"] == "FX-LxK"])
        imgs = sorted(set.intersection(*(set(acc[a]) for a in ARMS)))
        acc = {a: {i: acc[a][i] for i in imgs} for a in ARMS}
        st = stability(recs)
        d = dict(n_images=len(imgs), n_clusters=len(set(slide_of[i] for i in imgs)),
                 informative=ds in INFORMATIVE, acc={a: round(mean(acc[a].values()), 4) for a in ARMS},
                 stability_mean=round(mean(st[i] for i in imgs), 4),
                 stability_all_agree=round(mean(float(st[i] == 1.0) for i in imgs), 4), diff={})
        for x, y in DIFFS:
            G = clusters(acc, slide_of, x, y)
            d["diff"][f"{x}-{y}"] = boot_ci([G])
            if ds in INFORMATIVE:
                groups[f"{x}-{y}"].append(G)
        R["datasets"][ds] = d
        print(f"== {ds} ({'informative' if d['informative'] else 'UNINFORMATIVE'}) n={len(imgs)}  acc " +
              "  ".join(f"{a} {v:.3f}" for a, v in d["acc"].items()) +
              f"  | stability {d['stability_mean']:.3f}, all-K-agree {d['stability_all_agree']:.3f}")
        for k, v in d["diff"].items():
            print(f"   {k:14s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if all(ds in data for ds in INFORMATIVE):
        for k, G in groups.items():
            R["pooled_informative"][k] = boot_ci(G)
        pf = R["pooled_informative"]
        R["carry_forward"] = pf["FX-LxK-FX-L"][1] > 0
        R["dev_noninferior_delta005"] = pf["FX-LxK-B"][1] > -DELTA
        print("== pooled informative (D1 D2 D3 N4)")
        for k, v in pf.items():
            print(f"   {k:14s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        print(f"carry forward (pooled FX-LxK - FX-L lower > 0): {R['carry_forward']};  "
              f"dev non-inferior to B at delta 0.05: {R['dev_noninferior_delta005']}")
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
