"""Exploratory (dev only): BCxT-cal under different content-free probes."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import versions, pkey
from p2_c2_analyse import INFORMATIVE, boot_ci, load
from p2_bc_analyse import class_probs, PERCEIVER
from p2_bc_run import VIEWS
from explore_bc_fusion import pts
from explore_probe_run import PROBES
import v3_run

BC_RUN = Path("outputs/runs/p2bc_20261111T005014Z")
REF4B = Path("outputs/runs/p2c2_20261109T210945Z")
DATASETS = ["d1", "d2", "d3", "n1", "n4"]


def main(run):
    R, G, checks = {}, defaultdict(list), dict(c2={}, c3={})
    for ds in DATASETS:
        meta = json.loads((v3_run.DATA[ds][1] / "manifest.json").read_text())
        classes = meta["classes"]
        P = {}
        for l in open(BC_RUN / ds / f"probs_{PERCEIVER}.jsonl"):
            r = json.loads(l); P.setdefault(r["key"], r)
        Q = {}
        for l in open(run / ds / f"probes_{PERCEIVER}.jsonl"):
            r = json.loads(l); Q.setdefault(r["key"], r)
        priors = {"stored": class_probs(P, "__blank__", classes, VIEWS)}
        for name, g in PROBES.items():
            priors[name] = class_probs(Q, f"__probe_{name}__", classes, VIEWS if g is not None else ["id"])
            checks["c3"].setdefault(name, []).extend(r["mass"] for k, r in Q.items() if f"__probe_{name}__" in k)
        checks["c2"][ds] = max(abs(priors["gray128"][c] - priors["stored"][c]) for c in classes)
        ids = {r["image_id"] for r in P.values()} - {"__blank__"}
        img_p = {it["id"]: class_probs(P, it["id"], classes, VIEWS) for it in meta["items"] if it["id"] in ids}
        recs = []
        for name, pb in priors.items():
            for it in meta["items"]:
                if it["id"] not in img_p:
                    continue
                q = {c: img_p[it["id"]][c] / max(pb[c], 1e-9) for c in classes}
                for pr, kind in versions(it, classes):
                    x, y = q[pr[0]], q[pr[1]]
                    pa = x / (x + y) if x + y > 0 else 0.5
                    recs.append(dict(id=it["id"], cls=it["cls"], slide=it["slide"], kind=kind, arm=f"cal_{name}",
                                     pair=pkey(pr), pA=pa, pB=1 - pa))
        ref = [r for r in load(REF4B / ds / f"decisions_{PERCEIVER}.jsonl") if r["arm"] == "B"]
        pt, slide_of = pts(recs + ref)
        arms = ["B"] + [f"cal_{n}" for n in priors]
        units = sorted({(i, p) for (a, i, p) in pt if a == "B"}, key=lambda u: (u[0], sorted(u[1])))
        units = [u for u in units if all((a, *u) in pt for a in arms)]
        acc = {}
        for a in arms:
            by = defaultdict(list)
            for (i, p) in units:
                by[i].append(float(pt[(a, i, p)] > 0.5))
            acc[a] = {i: mean(v) for i, v in by.items()}
        R[ds] = dict(priors={n: {c: round(v, 4) for c, v in pb.items()} for n, pb in priors.items()},
                     acc={a: round(mean(acc[a].values()), 4) for a in arms}, diff={})
        for a in arms[1:]:
            by = defaultdict(list)
            for i in acc[a]:
                by[slide_of[i]].append(acc[a][i] - acc["B"][i])
            g = [by[s] for s in sorted(by)]
            R[ds]["diff"][a] = boot_ci([g])
            if ds in INFORMATIVE:
                G[a].append(g)
    pooled = {a: boot_ci(g) for a, g in G.items()}
    mass_ok = {n: median(v) >= 0.5 for n, v in checks["c3"].items()}
    checks = dict(c1=pooled["cal_stored"][0], c1_pass=abs(pooled["cal_stored"][0] - 0.0781) < 1e-4,
                  c2=checks["c2"], c2_pass=all(v < 1e-3 for v in checks["c2"].values()),
                  c3={n: round(median(v), 4) for n, v in checks["c3"].items()}, c3_pass=mass_ok)
    ref0 = pooled["cal_stored"][0]
    per_probe = {n: dict(pooled=pooled[f"cal_{n}"], noninf=pooled[f"cal_{n}"][1] > -0.05,
                         shift=round(pooled[f"cal_{n}"][0] - ref0, 4)) for n in PROBES if mass_ok[n]}
    insensitive = all(v["noninf"] and abs(v["shift"]) <= 0.02 for v in per_probe.values())
    for ds in DATASETS:
        print(f"== {ds}" + ("" if ds in INFORMATIVE else " (not pooled)"))
        for a in R[ds]["acc"]:
            d = R[ds]["diff"].get(a)
            pr = R[ds]["priors"].get(a[4:]) if a.startswith("cal_") else None
            print(f"   {a:14s} {R[ds]['acc'][a]:.3f}" + (f"  −B {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  prior {pr}" if d else ""))
    print("== pooled d1 d2 d3 n4: BCxT_cal − B")
    for a, v in pooled.items():
        print(f"   {a:14s} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    print("checks:", json.dumps(checks))
    print("per probe:", json.dumps(per_probe))
    print("READING:", "insensitive to the probe" if insensitive else
          "SENSITIVE: " + ", ".join(n for n, v in per_probe.items() if not (v["noninf"] and abs(v["shift"]) <= 0.02)))
    (run / "analysis.json").write_text(json.dumps(dict(datasets=R, pooled=pooled, checks=checks, per_probe=per_probe,
                                                       insensitive=insensitive), indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
