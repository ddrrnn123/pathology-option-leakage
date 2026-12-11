"""Held-out test analysis (prereg_20261111_test_n5n6 §4-5)."""
import json, math, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_tasks
from confirm_analyse import p_truth
from confirm_run import pkey, versions
from p2_c2_analyse import load
from p2_bc_analyse import build, class_probs, PERCEIVER
from p2_bc_run import VIEWS
from v2_analyse import analyse as v2_analyse_cell
import v3_run

BOOT = 10_000
ARMS = ["B", "B_direct", "FX-L", "FX-L72", "BCxT", "BCxT-cal", "MEAN"]
TESTED = ["BCxT-cal", "MEAN"]
NONINF, INFORMATIVE_ACC = 0.05, 0.65
PREVALENCE = {"n5": {"G1": 245, "G2": 210, "G3": 97}, "n6": {"G1": 43, "G2": 61, "G3": 48}}
DEV = dict(sets=["d1", "d2", "d3", "n4"], bc=Path("outputs/runs/p2bc_20261111T005014Z"),
           dec=lambda d: Path("outputs/runs/p2c2_20261109T210945Z") / d / f"decisions_{PERCEIVER}.jsonl",
           rx=lambda d: Path("outputs/runs/p2rx_20261110T194802Z") / d / "decisions_rx.jsonl")


def boot(groups_per_ds, seed, alpha):
    rng = random.Random(seed)
    est = mean(mean(v for g in G for v in g) for G in groups_per_ds)
    bs = []
    for _ in range(BOOT):
        bs.append(mean(mean([v for g in (rng.choice(G) for _ in G) for v in g]) for G in groups_per_ds))
    bs.sort()
    return [round(est, 4), round(bs[int(alpha / 2 * BOOT)], 4), round(bs[int((1 - alpha / 2) * BOOT) - 1], 4)]


def cal_records(ds, bc_dir):
    task, mdir, _ = v3_run.DATA[ds]
    meta = json.loads((mdir / "manifest.json").read_text())
    classes = meta["classes"]
    P = {}
    for l in open(bc_dir / ds / f"probs_{PERCEIVER}.jsonl"):
        r = json.loads(l)
        P.setdefault(r["key"], r)
    pb = class_probs(P, "__blank__", classes, VIEWS)
    ids = {r["image_id"] for r in P.values()} - {"__blank__"}
    out = []
    for it in meta["items"]:
        if it["id"] not in ids:
            continue
        p = class_probs(P, it["id"], classes, VIEWS)
        q = {c: p[c] / max(pb[c], 1e-9) for c in classes}
        for pr, kind in versions(it, classes):
            x, y = q[pr[0]], q[pr[1]]
            pa = x / (x + y) if x + y > 0 else 0.5
            out.append(dict(id=it["id"], cls=it["cls"], slide=it["slide"], kind=kind, arm="BCxT-cal",
                            pair=pkey(pr), pA=pa, pB=1 - pa))
    return out, {c: round(v, 4) for c, v in pb.items()}, meta


def cell(ds, bc_dir, dec_path, rx_path):
    bc, missing, desc = build(ds, bc_dir)
    sym = defaultdict(set)
    for r in bc:
        if r["arm"] in ("BC", "BCxT"):
            a, b = r["pair"].split("|")
            sym[(r["id"], r["arm"], frozenset((a, b)))].add(round(r["pA"] if a < b else r["pB"], 12))
    asym = sum(len(v) != 1 for v in sym.values())
    cal, pblank, meta = cal_records(ds, bc_dir)
    dec = load(dec_path)
    rx = [dict(r, arm="FX-L72") for r in load(rx_path) if r["arm"] == "FX-L"]
    recs = [r for r in bc if r["arm"] == "BCxT"] + cal + [r for r in dec if r["arm"] in ("B", "FX-L") and
                                                          r.get("cond", "real") == "real"] + rx
    pt, slide_of, cls_of, direct = defaultdict(list), {}, {}, defaultdict(list)
    for r in recs:
        if r["kind"] != "truth":
            continue
        slide_of[r["id"]], cls_of[r["id"]] = r["slide"], r["cls"]
        pt[(r["arm"], r["id"], frozenset(r["pair"].split("|")))].append(p_truth(r, r["cls"]))
        if r["arm"] == "B" and "direct" in r:
            direct[(r["id"], frozenset(r["pair"].split("|")))].append(
                float(r["direct"] == ("A" if r["pair"].split("|")[0] == r["cls"] else "B")))
    pt = {k: mean(v) for k, v in pt.items()}
    units = sorted({(i, p) for (a, i, p) in pt if a == "B"}, key=lambda u: (u[0], sorted(u[1])))
    base = ["B", "FX-L", "FX-L72", "BCxT", "BCxT-cal"]
    complete = [u for u in units if all((a, *u) in pt for a in base)]
    C = {a: {u: float(pt[(a, *u)] > 0.5) for u in complete} for a in base}
    C["MEAN"] = {u: float((pt[("BCxT-cal", *u)] + pt[("FX-L72", *u)]) / 2 > 0.5) for u in complete}
    if direct:
        C["B_direct"] = {u: mean(direct[u]) for u in complete}
    acc = {}
    for a, d in C.items():
        img = defaultdict(list)
        for (i, p), v in d.items():
            img[i].append(v)
        acc[a] = {i: mean(v) for i, v in img.items()}
    v2 = v2_analyse_cell([r for r in dec if "implied" in r], meta["classes"]) if any("implied" in r for r in dec) \
        else {}
    checks = dict(bc_images_missing=missing, bc_pair_asym=asym, units=len(units), units_complete=len(complete),
                  fx_pull_check=v2.get("H1p_check", {}).get("FX-L"))
    return acc, slide_of, cls_of, dict(checks=checks, blank_BCxT=pblank, bc_desc=desc,
                                       B_pull=v2.get("option_pull", {}).get("B"),
                                       blank=v2.get("blank", {}))


def groups(acc, slide_of, x, y=None):
    by = defaultdict(list)
    for i in acc[x]:
        by[slide_of[i]].append(acc[x][i] - (acc[y][i] if y else 0.0))
    return [by[s] for s in sorted(by)]


def main():
    mode = sys.argv[1]
    if mode == "dev":
        sets, seed, alpha_p = DEV["sets"], 20261109, 0.05
        paths = {d: (DEV["bc"], DEV["dec"](d), DEV["rx"](d)) for d in sets}
    else:
        run = Path(mode)
        sets, seed, alpha_p = ["n5", "n6"], 20261111, 0.025
        paths = {d: (run, run / d / f"decisions_{PERCEIVER}.jsonl", run / "rx" / d / "decisions_rx.jsonl")
                 for d in sets}
    R, cells, fail = dict(datasets={}, pooled={}), {}, False
    for d in sets:
        acc, slide_of, cls_of, info = cell(d, *paths[d])
        c = info["checks"]
        fx_ok = c["fx_pull_check"] is None or c["fx_pull_check"]["passed"]
        bad = c["bc_images_missing"] or c["bc_pair_asym"] or c["units"] != c["units_complete"] or not fx_ok
        fail |= bool(bad)
        cells[d] = (acc, slide_of, cls_of)
        per = {a: round(mean(v.values()), 4) for a, v in acc.items()}
        diffs = {a: boot([groups(acc, slide_of, a, "B")], seed, 0.05) for a in acc if a != "B"}
        prev = {}
        if d in PREVALENCE:
            w = PREVALENCE[d]
            tot = sum(w.values())
            for a in ["B"] + TESTED:
                by_c = defaultdict(list)
                for i, v in acc[a].items():
                    by_c[cls_of[i]].append(v)
                prev[a] = round(sum(w[k] / tot * mean(v) for k, v in by_c.items()), 4)
        per_class = {a: {k: round(mean(v for i, v in acc[a].items() if cls_of[i] == k), 4)
                         for k in sorted(set(cls_of.values()))} for a in ["B"] + TESTED}
        R["datasets"][d] = dict(info, acc=per, diff_vs_B=diffs, informative=per["B"] >= INFORMATIVE_ACC,
                                prevalence_weighted=prev, per_class=per_class)
    print(json.dumps({d: v["checks"] for d, v in R["datasets"].items()}, indent=1))
    if fail:
        print("CHECK FAILED: no numbers reported")
        return 1
    G = lambda a, y="B", ss=sets: [groups(cells[d][0], cells[d][1], a, y) for d in ss]
    for a in ARMS:
        if a == "B" or not all(a in cells[d][0] for d in sets):
            continue
        R["pooled"][f"{a}-B"] = boot(G(a), seed, 0.05)
    for a in TESTED:
        R["pooled"][f"{a}-B (primary interval)"] = boot(G(a), seed, alpha_p)
    inf = [d for d in sets if R["datasets"][d]["informative"]]
    if mode != "dev" and inf != sets and inf:
        for a in TESTED:
            R["pooled"][f"{a}-B informative only"] = boot(G(a, ss=inf), seed, alpha_p)
    if mode != "dev":
        R["rules"] = {a: dict(beats_B=R["pooled"][f"{a}-B (primary interval)"][1] > 0,
                              non_inferior=R["pooled"][f"{a}-B (primary interval)"][1] > -NONINF) for a in TESTED}
    for d, v in R["datasets"].items():
        print(f"== {d}{'' if v['informative'] else ' (UNINFORMATIVE: B < 0.65)'}  blank BCxT {v['blank_BCxT']}  "
              f"B pull {v['B_pull']}")
        for a, x in v["acc"].items():
            dd = v["diff_vs_B"].get(a)
            print(f"   {a:10s} {x:.3f}" + (f"   −B {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]" if dd else ""))
        if v["prevalence_weighted"]:
            print("   prevalence-weighted:", v["prevalence_weighted"], " per class:", v["per_class"])
    print("== pooled", sets)
    for k, x in R["pooled"].items():
        print(f"   {k:34s} {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]")
    if "rules" in R:
        print("rules:", R["rules"])
    if mode != "dev":
        (Path(mode) / "analysis_test.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
