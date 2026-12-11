"""Option-blind baselines vs calibrated direct classification (exploratory on dev, post hoc on test)."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
import p4_test_analyse as T

DEV_POOL, DEV_EXTRA, FXG_SETS, TEST_SETS = ["d1", "d2", "d3", "n4"], ["n1"], ["d1", "d2", "d3"], ["n5", "n6"]
NEW = {"d1": "D1", "d2": "D2", "d3": "D3", "n4": "D4", "n1": "D5", "n5": "T1", "n6": "T2"}
P2BC, P2C2, P2RX = ROOT / "outputs/runs/p2bc_20261111T005014Z", ROOT / "outputs/runs/p2c2_20261109T210945Z", \
    ROOT / "outputs/runs/p2rx_20261110T194802Z"
V2, TEST = ROOT / "outputs/runs/v2_20261027T152026Z", ROOT / "outputs/runs/p4test_20261117T170804Z"
OUT = ROOT / "outputs/analysis/noleak.json"
ARMS = ["B", "A", "FX-L", "A72", "FX-L72", "BCxT", "BCxT-cal"]


def boot(groups_per_ds, seed, alpha=0.05):
    rng = random.Random(seed)
    est = mean(mean(v for g in G for v in g) for G in groups_per_ds)
    bs = []
    for _ in range(T.BOOT):
        bs.append(mean(mean([v for g in (rng.choice(G) for _ in G) for v in g]) for G in groups_per_ds))
    bs.sort()
    return [est, bs[int(alpha / 2 * T.BOOT)], bs[int((1 - alpha / 2) * T.BOOT) - 1]]


def image_acc(recs, arms):
    pt, slide_of = defaultdict(list), {}
    for r in recs:
        if r["kind"] != "truth" or r.get("cond", "real") != "real" or r["arm"] not in arms:
            continue
        slide_of[r["id"]] = r["slide"]
        pt[(r["arm"], r["id"], frozenset(r["pair"].split("|")))].append(T.p_truth(r, r["cls"]))
    units = {a: {(i, p) for (x, i, p) in pt if x == a} for a in arms}
    common = set.intersection(*units.values())
    acc = {}
    for a in arms:
        img = defaultdict(list)
        for (i, p) in common:
            img[i].append(float(mean(pt[(a, i, p)]) > 0.5))
        acc[a] = {i: mean(v) for i, v in img.items()}
    return acc, slide_of, {a: len(u) for a, u in units.items()}, len(common)


def main_cell(ds, bc_dir, dec_path, rx_path):
    bc, missing, _ = T.build(ds, bc_dir)
    cal, _, _ = T.cal_records(ds, bc_dir)
    dec = T.load(dec_path)
    rx = [dict(r, arm=r["arm"] + "72") for r in T.load(rx_path) if r["arm"] in ("A", "FX-L")]
    recs = [r for r in bc if r["arm"] == "BCxT"] + cal + [r for r in dec if r["arm"] in ("B", "A", "FX-L")] + rx
    acc, slide_of, n_units, n_common = image_acc(recs, ARMS)
    return acc, slide_of, dict(bc_images_missing=missing, units_per_arm=n_units, units_common=n_common)


def fxg_cell(ds):
    acc, slide_of, n_units, n_common = image_acc(T.load(V2 / ds / f"decisions_{T.PERCEIVER}.jsonl"), ["B", "FX-G"])
    return acc, slide_of, dict(units_per_arm=n_units, units_common=n_common)


def G(cells, sets, x, y=None):
    return [T.groups(cells[d][0], cells[d][1], x, y) for d in sets]


def summarise(cells, sets, seed, comps):
    out = {"acc": {}, "diff": {}}
    for d in sets:
        out["acc"][NEW[d]] = {a: mean(v.values()) for a, v in cells[d][0].items()}
        out["diff"][NEW[d]] = {f"{x}-{y}": boot(G(cells, [d], x, y), seed) for x, y in comps}
    return out


def pooled(cells, sets, seed, arms, comps):
    return dict(acc={a: mean(mean(cells[d][0][a].values()) for d in sets) for a in arms},
                diff={f"{x}-{y}": boot(G(cells, sets, x, y), seed) for x, y in comps})


def main():
    checks, R = {}, {"note": "dev: exploratory unless marked prereg; test: post hoc. 95% CI, unrounded."}
    dev = {}
    for d in DEV_POOL + DEV_EXTRA:
        acc, slide_of, c = main_cell(d, P2BC, P2C2 / d / f"decisions_{T.PERCEIVER}.jsonl",
                                     P2RX / d / "decisions_rx.jsonl")
        dev[d], checks[NEW[d]] = (acc, slide_of), c
    comps = [("A", "B"), ("A72", "B"), ("FX-L", "B"), ("FX-L72", "B"), ("BCxT", "A"), ("BCxT-cal", "A"),
             ("BCxT", "A72"), ("BCxT-cal", "A72"), ("BCxT", "FX-L"), ("BCxT-cal", "FX-L"),
             ("BCxT", "FX-L72"), ("BCxT-cal", "FX-L72"), ("BCxT", "B"), ("BCxT-cal", "B"), ("BCxT-cal", "BCxT")]
    R["dev"] = summarise(dev, DEV_POOL + DEV_EXTRA, 20261109, comps)
    R["dev"]["pooled_D1-D4"] = pooled(dev, DEV_POOL, 20261109, ARMS, comps)
    fxg = {}
    for d in FXG_SETS:
        acc, slide_of, c = fxg_cell(d)
        ids_v2, ids_main = set(acc["FX-G"]), set(dev[d][0]["BCxT"])
        b_same = max(abs(acc["B"][i] - dev[d][0]["B"][i]) for i in ids_v2 & ids_main)
        sl_same = all(slide_of[i] == dev[d][1][i] for i in ids_v2 & ids_main)
        c.update(images_v2=len(ids_v2), images_main=len(ids_main), images_same=ids_v2 == ids_main,
                 slides_same=sl_same, max_abs_B_acc_diff_v2_vs_p2c2=b_same)
        checks[NEW[d] + "_FXG"] = c
        merged = {**{f"{a}": v for a, v in acc.items()}, "BCxT": dev[d][0]["BCxT"], "BCxT-cal": dev[d][0]["BCxT-cal"]}
        fxg[d] = (merged, slide_of)
    fcomps = [("FX-G", "B"), ("BCxT", "FX-G"), ("BCxT-cal", "FX-G")]
    R["dev_fxg"] = summarise(fxg, FXG_SETS, 20261109, fcomps)
    R["dev_fxg"]["pooled_D1-D3"] = pooled(fxg, FXG_SETS, 20261109, ["B", "FX-G", "BCxT", "BCxT-cal"], fcomps)
    R["dev_fxg"]["main_run_pooled_D1-D3"] = pooled(dev, FXG_SETS, 20261109, ARMS, comps)
    test = {}
    for d in TEST_SETS:
        acc, slide_of, c = main_cell(d, TEST, TEST / d / f"decisions_{T.PERCEIVER}.jsonl",
                                     TEST / "rx" / d / "decisions_rx.jsonl")
        test[d], checks[NEW[d]] = (acc, slide_of), c
    R["test"] = summarise(test, TEST_SETS, 20261111, comps)
    R["test"]["pooled_T1-T2"] = pooled(test, TEST_SETS, 20261111, ARMS, comps)
    R["test"]["T1_only"] = pooled(test, ["n5"], 20261111, ARMS, comps)
    R["checks"] = checks
    p2bc = json.loads((ROOT / "outputs/analysis/p2bc.json").read_text())
    p4 = json.loads((ROOT / "outputs/analysis/p4test.json").read_text())
    ch = json.loads((TEST / "explore_channel.json").read_text())["pooled"]
    rep = dict(
        dev_BCxT_minus_FXL=(R["dev"]["pooled_D1-D4"]["diff"]["BCxT-FX-L"], "+0.076 [+0.043, +0.114]"),
        dev_FXL_minus_B=(R["dev"]["pooled_D1-D4"]["diff"]["FX-L-B"], "-0.068 [-0.107, -0.032]"),
        dev_A_acc={NEW[d]: R["dev"]["acc"][NEW[d]]["A"] for d in DEV_POOL + DEV_EXTRA},
        dev_A_acc_expected="D1 0.643 D2 0.643 D3 0.548 D4 0.652 D5 0.588",
        test_BCxTcal_minus_FXL=(R["test"]["pooled_T1-T2"]["diff"]["BCxT-cal-FX-L"], ch["BCxT-cal-FX-L"],
                                "+0.173 [+0.101, +0.243]"),
        test_FXL_minus_B=(R["test"]["pooled_T1-T2"]["diff"]["FX-L-B"], p4["pooled"].get("FX-L-B"),
                          "-0.090 [-0.134, -0.047]"),
        test_BCxTcal_minus_B=(R["test"]["pooled_T1-T2"]["diff"]["BCxT-cal-B"], p4["pooled"].get("BCxT-cal-B")),
        test_FXL72_minus_B=(R["test"]["pooled_T1-T2"]["diff"]["FX-L72-B"], p4["pooled"].get("FX-L72-B")),
        p2bc_keys=[k for k in p2bc.get("pooled", {})][:20],
    )
    R["reproduction"] = rep
    OUT.write_text(json.dumps(R, indent=1))
    print(json.dumps(dict(checks=checks, reproduction=rep), indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
