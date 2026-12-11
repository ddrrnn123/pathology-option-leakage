"""Exploratory (dev only): BCxT with blank-prior calibration, and its fusion with FX-L."""
import json, math, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_analyse import p_truth
from p2_c2_analyse import INFORMATIVE, boot_ci, load
from p2_bc_analyse import build, class_probs, PERCEIVER
from p2_bc_run import VIEWS
import v3_run

BC_RUN = Path("outputs/runs/p2bc_20261111T005014Z")
REF4B = Path("outputs/runs/p2c2_20261109T210945Z")
RX = Path("outputs/runs/p2rx_20261110T194802Z")
DATASETS = ["d1", "d2", "d3", "n1", "n4"]
EPS = 1e-6


def pts(recs):
    by, slide_of = defaultdict(list), {}
    for r in recs:
        if r["kind"] != "truth":
            continue
        slide_of[r["id"]] = r["slide"]
        by[(r["arm"], r["id"], frozenset(r["pair"].split("|")))].append(p_truth(r, r["cls"]))
    return {k: mean(v) for k, v in by.items()}, slide_of


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def calibrated(ds):
    task, mdir, _ = v3_run.DATA[ds]
    meta = json.loads((mdir / "manifest.json").read_text())
    classes = meta["classes"]
    P = {}
    for l in open(BC_RUN / ds / f"probs_{PERCEIVER}.jsonl"):
        r = json.loads(l)
        P.setdefault(r["key"], r)
    pb = class_probs(P, "__blank__", classes, VIEWS)
    out = []
    from confirm_run import versions, pkey
    ids = {r["image_id"] for r in P.values()} - {"__blank__"}
    for it in meta["items"]:
        if it["id"] not in ids:
            continue
        p = class_probs(P, it["id"], classes, VIEWS)
        q = {c: p[c] / max(pb[c], 1e-9) for c in classes}
        for pr, kind in versions(it, classes):
            x, y = q[pr[0]], q[pr[1]]
            pa = x / (x + y) if x + y > 0 else 0.5
            out.append(dict(id=it["id"], cls=it["cls"], slide=it["slide"], kind=kind, arm="BCxT_cal",
                            pair=pkey(pr), pA=pa, pB=1 - pa))
    return out, {c: round(v, 4) for c, v in pb.items()}


def main():
    R, G, comp = {}, defaultdict(list), defaultdict(lambda: [0, 0, 0, 0])
    for ds in DATASETS:
        bc, _, _ = build(ds, BC_RUN)
        cal, pblank = calibrated(ds)
        ref = [r for r in load(REF4B / ds / f"decisions_{PERCEIVER}.jsonl") if r["arm"] in ("B", "FX-L")]
        rx = [dict(r, arm="FX-L72") for r in load(RX / ds / "decisions_rx.jsonl") if r["arm"] == "FX-L"]
        pt, slide_of = pts([r for r in bc if r["arm"] == "BCxT"] + cal + ref + rx)
        units = sorted({(i, pr) for (a, i, pr) in pt if a == "B"}, key=lambda u: (u[0], sorted(u[1])))
        base = ["B", "FX-L", "FX-L72", "BCxT", "BCxT_cal"]
        units = [u for u in units if all((a, *u) in pt for a in base)]
        V = {a: {u: pt[(a, *u)] for u in units} for a in base}
        C = {a: {u: float(v > 0.5) for u, v in V[a].items()} for a in base}
        for x, y in (("BCxT", "FX-L72"), ("BCxT", "FX-L"), ("BCxT_cal", "FX-L72")):
            C[f"MEAN({x},{y})"] = {u: float((V[x][u] + V[y][u]) / 2 > 0.5) for u in units}
            C[f"POE({x},{y})"] = {u: float(logit(V[x][u]) + logit(V[y][u]) > 0) for u in units}
            C[f"ORACLE({x},{y})"] = {u: max(C[x][u], C[y][u]) for u in units}
        for u in units:
            k = comp[ds if ds in INFORMATIVE else "n1"]
            xw, yw = C["BCxT"][u] == 0, C["FX-L72"][u] == 0
            k[0] += xw; k[1] += xw and not yw; k[2] += yw; k[3] += yw and not xw
        img = {a: defaultdict(list) for a in C}
        for a in C:
            for (i, pr), v in C[a].items():
                img[a][i].append(v)
        acc = {a: {i: mean(v) for i, v in d.items()} for a, d in img.items()}
        R[ds] = dict(blank_BCxT=pblank, n_images=len(acc["B"]), acc={a: round(mean(v.values()), 4) for a, v in acc.items()},
                     diff_vs_B={})
        for a in acc:
            if a == "B":
                continue
            by = defaultdict(list)
            for i in acc[a]:
                by[slide_of[i]].append(acc[a][i] - acc["B"][i])
            g = [by[s] for s in sorted(by)]
            R[ds]["diff_vs_B"][a] = boot_ci([g])
            if ds in INFORMATIVE:
                G[a].append(g)
    pooled = {a: boot_ci(g) for a, g in G.items()}
    for ds in DATASETS:
        print(f"== {ds} n={R[ds]['n_images']}  blank BCxT {R[ds]['blank_BCxT']}")
        for a, v in R[ds]["acc"].items():
            d = R[ds]["diff_vs_B"].get(a)
            print(f"   {a:26s} {v:.3f}" + (f"   −B {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else ""))
    print("== pooled D1 D2 D3 N4: arm − B")
    for a, v in pooled.items():
        print(f"   {a:26s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    print("== complementarity (BCxT vs FX-L72), unit counts: BCxT wrong / of which FX-L72 right / FX-L72 wrong / of which BCxT right")
    for k, v in comp.items():
        print(f"   {k}: {v[0]} / {v[1]} ({v[1]/max(v[0],1):.2f})   {v[2]} / {v[3]} ({v[3]/max(v[2],1):.2f})")
    worth = {a: v[0] >= 0.02 and v[1] > 0 for a, v in pooled.items() if a.startswith(("MEAN", "POE"))}
    print("worth a prereg (pooled fusion − B ≥ +0.02 and lower > 0):", worth)
    out = Path("results") / "explore_bc_fusion_20261111"
    out.mkdir(exist_ok=True)
    (out / "result.json").write_text(json.dumps(dict(datasets=R, pooled=pooled, complementarity=comp, worth=worth), indent=1))


if __name__ == "__main__":
    sys.exit(main())
