"""Exploratory: how much of each decision is carried by the stripped evidence."""
import json, random, sys
from collections import defaultdict
from statistics import mean

CLASSES = {"d1": ["NORM", "HP", "TA", "TVA"], "d2": ["NC", "G3", "G4", "G5"], "d3": ["NC", "G3", "G4", "G5"]}
PERCEIVERS = ["patho-r1-7b", "qwen2.5-vl-72b"]
BOOT, SEED = 10000, 20261023
DIFFS = [("FX-L", "B"), ("FX-G", "B"), ("FX-L", "A"), ("FX-G", "A"), ("FX-L", "FX-G")]


def p_truth(r, t):
    a, _ = r["pair"].split("|")
    s = r["pA"] + r["pB"]
    pa = r["pA"] / s if s > 0 else 0.5
    return pa if a == t else 1 - pa


def cluster_ci(per_image, slide_of):
    by_slide = defaultdict(list)
    for i, v in per_image.items():
        by_slide[slide_of[i]].append(v)
    slides = sorted(by_slide)
    rng = random.Random(SEED)
    boots = sorted(mean([v for s in (rng.choice(slides) for _ in slides) for v in by_slide[s]]) for _ in range(BOOT))
    return [round(mean(per_image.values()), 4), round(boots[int(0.025 * BOOT)], 4), round(boots[int(0.975 * BOOT) - 1], 4)]


def cell(path, classes):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    slide_of, cls_of = {}, {}
    for line in open(path):
        r = json.loads(line)
        if r["cond"] != "real" or r["kind"] != "truth":
            continue
        t = r["cls"]
        slide_of[r["id"]], cls_of[r["id"]] = r["slide"], t
        a, b = r["pair"].split("|")
        by[r["arm"]][r["id"]][b if a == t else a].append(r)
    dec, trail, pair_acc = defaultdict(dict), defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for arm, imgs in by.items():
        for i, pp in imgs.items():
            t = cls_of[i]
            d_i, t_i = [], []
            for o, rs in pp.items():
                d = mean(p_truth(r, t) for r in rs) > 0.5
                q_t = mean(r["implied"][classes.index(t)] for r in rs)
                q_o = mean(r["implied"][classes.index(o)] for r in rs)
                d_i.append(float(d))
                t_i.append(float(q_t > q_o))
                pair_acc[arm][(t, o)].append(float(d))
            dec[arm][i], trail[arm][i] = mean(d_i), mean(t_i)
    out = {"n_images": len(cls_of), "decision": {}, "trail": {}, "gap": {}, "diff_decision": {}, "diff_trail": {},
           "pair_decision": {}}
    for arm in dec:
        out["decision"][arm] = cluster_ci(dec[arm], slide_of)
        out["trail"][arm] = cluster_ci(trail[arm], slide_of)
        out["gap"][arm] = cluster_ci({i: dec[arm][i] - trail[arm][i] for i in dec[arm]}, slide_of)
        out["pair_decision"][arm] = {f"{t}>{o}": round(mean(v), 3) for (t, o), v in
                                     sorted(pair_acc[arm].items(), key=lambda k: (classes.index(k[0][0]), classes.index(k[0][1])))}
    for x, y in DIFFS:
        if x in dec and y in dec:
            common = set(dec[x]) & set(dec[y])
            out["diff_decision"][f"{x}-{y}"] = cluster_ci({i: dec[x][i] - dec[y][i] for i in common}, slide_of)
            out["diff_trail"][f"{x}-{y}"] = cluster_ci({i: trail[x][i] - trail[y][i] for i in common}, slide_of)
    return out


def main():
    run = sys.argv[1]
    R = {f"{d}/{p}": cell(f"{run}/{d}/decisions_{p}.jsonl", CLASSES[d]) for d in CLASSES for p in PERCEIVERS}
    with open(f"{run}/explore_trail.json", "w") as f:
        json.dump(R, f, indent=1)
    for k, v in R.items():
        print(f"\n== {k} (n={v['n_images']})")
        for arm in v["decision"]:
            print(f"  {arm:5s} decision {v['decision'][arm][0]:.3f}  trail {v['trail'][arm][0]:.3f}  gap {v['gap'][arm]}")
        for name, ci in v["diff_decision"].items():
            print(f"  {name:10s} decision {ci}  trail {v['diff_trail'][name]}")


if __name__ == "__main__":
    main()
