"""Shared code for the calibration robustness check (post hoc)."""
import json, math, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
from confirm_run import versions, pkey
import p2_c2_analyse
from p2_c2_analyse import INFORMATIVE, load
from p2_bc_analyse import class_probs, PERCEIVER
from p2_bc_run import VIEWS, orders
from explore_bc_fusion import pts
import v3_run

BC_RUN = ROOT / "outputs/runs/p2bc_20261111T005014Z"
REF4B = ROOT / "outputs/runs/p2c2_20261109T210945Z"
DATASETS = ["d1", "d2", "d3", "n1", "n4"]
NAMES = dict(d1="UniToPatho-test", d2="SICAPv2-test", d3="SICAPv2-train", n1="UniToPatho-train", n4="LungHist700")


def boot_ci_unrounded(groups_per_ds):
    SEED, BOOT = p2_c2_analyse.SEED, p2_c2_analyse.BOOT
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
    return [est, bs[int(0.025 * BOOT)], bs[int(0.975 * BOOT) - 1]]


def meta_of(ds):
    return json.loads((v3_run.DATA[ds][1] / "manifest.json").read_text())


def load_P(path):
    P = {}
    for l in open(path):
        r = json.loads(l)
        P.setdefault(r["key"], r)
    return P


def stored_P(ds):
    return load_P(BC_RUN / ds / f"probs_{PERCEIVER}.jsonl")


def forward_norm(P, iid, classes, views):
    out = []
    for v in views:
        for oi, o in enumerate(orders(classes)):
            r = P[f"BC|{iid}|{v}|{oi}"]
            s = sum(r["p"])
            out.append({c: (r["p"][L] / s if s > 0 else 0.25) for L, c in enumerate(o)})
    return out


def log_mean_probs(P, iid, classes, views):
    F = forward_norm(P, iid, classes, views)
    return {c: mean(math.log(f[c]) for f in F) for c in classes}


def ratio_recs(meta, img_p, prior, arm):
    recs = []
    for it in meta["items"]:
        if it["id"] not in img_p:
            continue
        q = {c: img_p[it["id"]][c] / max(prior[c], 1e-9) for c in meta["classes"]}
        for pr, kind in versions(it, meta["classes"]):
            x, y = q[pr[0]], q[pr[1]]
            pa = x / (x + y) if x + y > 0 else 0.5
            recs.append(dict(id=it["id"], cls=it["cls"], slide=it["slide"], kind=kind, arm=arm, pair=pkey(pr),
                             pA=pa, pB=1 - pa))
    return recs


def log_recs(meta, img_l, prior_l, arm):
    recs = []
    for it in meta["items"]:
        if it["id"] not in img_l:
            continue
        s = {c: img_l[it["id"]][c] - prior_l[c] for c in meta["classes"]}
        for pr, kind in versions(it, meta["classes"]):
            d = s[pr[1]] - s[pr[0]]
            pa = 1.0 / (1.0 + math.exp(d))
            recs.append(dict(id=it["id"], cls=it["cls"], slide=it["slide"], kind=kind, arm=arm, pair=pkey(pr),
                             pA=pa, pB=1 - pa))
    return recs


def b_recs(ds):
    return [r for r in load(REF4B / ds / f"decisions_{PERCEIVER}.jsonl") if r["arm"] == "B"]


def evaluate(recs_by_ds, arms):
    R, G, correct = {}, defaultdict(list), {}
    for ds, recs in recs_by_ds.items():
        pt, slide_of = pts(recs + b_recs(ds))
        allarms = ["B"] + arms
        units = sorted({(i, p) for (a, i, p) in pt if a == "B"}, key=lambda u: (u[0], sorted(u[1])))
        units = [u for u in units if all((a, *u) in pt for a in allarms)]
        acc = {}
        correct[ds] = {a: {u: float(pt[(a, *u)] > 0.5) for u in units} for a in allarms}
        for a in allarms:
            by = defaultdict(list)
            for (i, p) in units:
                by[i].append(float(pt[(a, i, p)] > 0.5))
            acc[a] = {i: mean(v) for i, v in by.items()}
        R[ds] = dict(n_images=len(acc["B"]), n_units=len(units), n_clusters=len({slide_of[i] for i in acc["B"]}),
                     acc={a: mean(acc[a].values()) for a in allarms}, diff={})
        for a in arms:
            by = defaultdict(list)
            for i in acc[a]:
                by[slide_of[i]].append(acc[a][i] - acc["B"][i])
            g = [by[s] for s in sorted(by)]
            R[ds]["diff"][a] = boot_ci_unrounded([g])
            if ds in INFORMATIVE:
                G[a].append(g)
    pooled = {a: boot_ci_unrounded(g) for a, g in G.items()} if all(d in recs_by_ds for d in INFORMATIVE) else {}
    return R, pooled, correct
