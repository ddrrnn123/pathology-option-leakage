"""Direct classification analysis (prereg_20261109_blind_classify §4-5)."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import pkey, versions
from p2_c2_run import PERCEIVER
from p2_c2_analyse import INFORMATIVE, DELTA, load, per_image, clusters, boot_ci
from p2_bc_run import VIEWS, orders
import v3_run

REF4B = Path("outputs/runs/p2c2_20261109T210945Z")
ARMS = ["B", "FX-L", "BD", "BC", "BCxT"]
DIFFS = [("BCxT", "FX-L"), ("BCxT", "B"), ("BC", "FX-L"), ("BC", "B"), ("BCxT", "BC"), ("BC", "BD"), ("BD", "B")]
DATASETS = ["d1", "d2", "d3", "n1", "n4"]


def class_probs(P, iid, classes, views):
    per_view = []
    for v in views:
        acc = defaultdict(list)
        for oi, o in enumerate(orders(classes)):
            r = P[f"BC|{iid}|{v}|{oi}"]
            s = sum(r["p"])
            for L, c in enumerate(o):
                acc[c].append(r["p"][L] / s if s > 0 else 0.25)
        per_view.append({c: mean(acc[c]) for c in classes})
    return {c: mean(pv[c] for pv in per_view) for c in classes}


def build(ds, run):
    task, mdir, _ = v3_run.DATA[ds]
    meta = json.loads((mdir / "manifest.json").read_text())
    classes = meta["classes"]
    P = {}
    for l in open(run / ds / f"probs_{PERCEIVER}.jsonl"):
        r = json.loads(l)
        P.setdefault(r["key"], r)
    ids = {r["image_id"] for r in P.values()} - {"__blank__"}
    items = [it for it in meta["items"] if it["id"] in ids]
    missing, recs, top1, mass = 0, [], [], defaultdict(list)
    for r in P.values():
        if r["image_id"] != "__blank__":
            mass[r["arm"]].append(r["mass"])
    for it in items:
        iid = it["id"]
        need = [f"BC|{iid}|{v}|{oi}" for v in VIEWS for oi in range(len(classes))] + \
               [f"BD|{iid}|{pkey(pr)}" for pr, _ in versions(it, classes)]
        if not all(k in P for k in need):
            missing += 1
            continue
        pc = {"BC": class_probs(P, iid, classes, ["id"]), "BCxT": class_probs(P, iid, classes, VIEWS)}
        top1.append((it["cls"], max(pc["BC"], key=pc["BC"].get), max(pc["BCxT"], key=pc["BCxT"].get)))
        base = dict(id=iid, cls=it["cls"], slide=it["slide"], cond="real")
        for pr, kind in versions(it, classes):
            for arm, p in pc.items():
                x, y = p[pr[0]], p[pr[1]]
                pa = x / (x + y) if x + y > 0 else 0.5
                recs.append(dict(**base, kind=kind, arm=arm, pair=pkey(pr), pA=pa, pB=1 - pa))
            r = P[f"BD|{iid}|{pkey(pr)}"]
            recs.append(dict(**base, kind=kind, arm="BD", pair=pkey(pr), pA=r["p"][0], pB=r["p"][1]))
    blank = {}
    if all(f"BC|__blank__|{v}|{oi}" in P for v in VIEWS for oi in range(len(classes))):
        blank["BC_class_probs"] = {c: round(v, 4) for c, v in class_probs(P, "__blank__", classes, ["id"]).items()}
        blank["BCxT_class_probs"] = {c: round(v, 4) for c, v in class_probs(P, "__blank__", classes, VIEWS).items()}
    bd = [P[k] for k in P if k.startswith("BD|__blank__|")]
    if bd:
        blank["BD_share_A_over_B"] = round(mean(r["p"][0] > r["p"][1] for r in bd), 4)
    stats = {arm: dict(median_mass=round(median(v), 4), share_mass_lt_05=round(mean(m < 0.5 for m in v), 4))
             for arm, v in mass.items()}
    topk = {a: round(mean(t[0] == t[i] for t in top1), 4) for i, a in ((1, "BC"), (2, "BCxT"))} if top1 else {}
    return recs, missing, dict(blank=blank, mass=stats, top1_4way=topk, n_images=len(items))


def main():
    run = Path(sys.argv[1])
    ref_run = Path(sys.argv[2]) if len(sys.argv) > 2 else REF4B
    R, fail, G, data = {"checks": {}, "descriptive": {}, "datasets": {}, "pooled_informative": {}}, False, \
        defaultdict(list), {}
    for ds in DATASETS:
        if not (run / ds / f"probs_{PERCEIVER}.jsonl").exists():
            print(f"{ds}: no output, skipped"); continue
        recs, missing, desc = build(ds, run)
        sym = defaultdict(set)
        for r in recs:
            if r["arm"] in ("BC", "BCxT"):
                a, b = r["pair"].split("|")
                pt = r["pA"] if a < b else r["pB"]
                sym[(r["id"], r["arm"], frozenset((a, b)))].add(round(pt, 12))
        asym = sum(len(v) != 1 for v in sym.values())
        R["checks"][ds] = dict(images_missing_records=missing, pair_order_asymmetric=asym)
        fail |= bool(missing or asym)
        R["descriptive"][ds] = desc
        ref = [r for r in load(ref_run / ds / f"decisions_{PERCEIVER}.jsonl") if r["arm"] in ("B", "FX-L")]
        data[ds] = recs + ref
    print(json.dumps(R["checks"], indent=1))
    print(json.dumps(R["descriptive"], indent=1))
    if fail:
        print("CHECK FAILED: no numbers reported")
        (run / "analysis.json").write_text(json.dumps(R, indent=1))
        return 1
    for ds, recs in data.items():
        acc, slide_of = per_image(recs)
        imgs = sorted(set.intersection(*(set(acc[a]) for a in ARMS)))
        acc = {a: {i: acc[a][i] for i in imgs} for a in ARMS}
        d = dict(n_images=len(imgs), n_clusters=len({slide_of[i] for i in imgs}), informative=ds in INFORMATIVE,
                 acc={a: round(mean(acc[a].values()), 4) for a in ARMS}, diff={})
        for x, y in DIFFS:
            g = clusters(acc, slide_of, x, y)
            d["diff"][f"{x}-{y}"] = boot_ci([g])
            if ds in INFORMATIVE:
                G[f"{x}-{y}"].append(g)
        R["datasets"][ds] = d
        print(f"== {ds} ({'informative' if d['informative'] else 'UNINFORMATIVE'}) n={len(imgs)}  acc " +
              "  ".join(f"{a} {v:.3f}" for a, v in d["acc"].items()))
        for k, v in d["diff"].items():
            print(f"   {k:12s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if all(ds in data for ds in INFORMATIVE):
        for k, g in G.items():
            R["pooled_informative"][k] = boot_ci(g)
        pf = R["pooled_informative"]
        R["carry_forward"] = pf["BCxT-FX-L"][1] > 0
        R["dev_noninferior_to_B_delta005"] = pf["BCxT-B"][1] > -DELTA
        print("== pooled informative (D1 D2 D3 N4)")
        for k, v in pf.items():
            print(f"   {k:12s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        print(f"carry forward (pooled BCxT-FX-L lower > 0): {R['carry_forward']};  "
              f"dev non-inferior to B at delta 0.05 (pooled BCxT-B lower > -0.05): "
              f"{R['dev_noninferior_to_B_delta005']}")
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
