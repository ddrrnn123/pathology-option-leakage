"""Masked-evidence control analysis (prereg_20261028_mask_control §4-5)."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explore_v2_trail import CLASSES, cluster_ci, p_truth

PRIMARY, SECONDARY = "d3/patho-r1-7b", "d2/patho-r1-7b"


def cell(path, classes):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    slide_of, cls_of, masses = {}, {}, defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        masses[r["arm"]].append(r["reader_mass_mask"])
        if r["kind"] != "truth":
            continue
        t = r["cls"]
        slide_of[r["id"]], cls_of[r["id"]] = r["slide"], t
        a, b = r["pair"].split("|")
        by[r["arm"]][r["id"]][b if a == t else a].append(r)
    dec, ts, tm = (defaultdict(dict) for _ in range(3))
    for arm, imgs in by.items():
        for i, pp in imgs.items():
            t = cls_of[i]
            d_i, s_i, m_i = [], [], []
            for o, rs in pp.items():
                d_i.append(float(mean(p_truth(r, t) for r in rs) > 0.5))
                for key, acc in (("implied", s_i), ("implied_mask", m_i)):
                    acc.append(float(mean(r[key][classes.index(t)] for r in rs) > mean(r[key][classes.index(o)] for r in rs)))
            dec[arm][i], ts[arm][i], tm[arm][i] = mean(d_i), mean(s_i), mean(m_i)
    out = {"n_images": len(cls_of), "arms": {}}
    for arm in dec:
        out["arms"][arm] = dict(
            decision=cluster_ci(dec[arm], slide_of), trail_strip=cluster_ci(ts[arm], slide_of),
            trail_mask=cluster_ci(tm[arm], slide_of),
            gap_strip=cluster_ci({i: dec[arm][i] - ts[arm][i] for i in dec[arm]}, slide_of),
            gap_mask=cluster_ci({i: dec[arm][i] - tm[arm][i] for i in dec[arm]}, slide_of),
            reader_mass_mask_min=round(min(masses[arm]), 3),
            reader_mass_mask_below_085=sum(m < 0.85 for m in masses[arm]))
    if "B" in dec and "FX-L" in dec:
        common = set(dec["B"]) & set(dec["FX-L"])
        out["B_minus_FXL_gap_mask"] = cluster_ci(
            {i: (dec["B"][i] - tm["B"][i]) - (dec["FX-L"][i] - tm["FX-L"][i]) for i in common}, slide_of)
        out["FXL_minus_B_trail_mask"] = cluster_ci({i: tm["FX-L"][i] - tm["B"][i] for i in common}, slide_of)
        g, c = out["arms"]["B"]["gap_mask"], out["B_minus_FXL_gap_mask"]
        out["verdict"] = ("upheld" if g[1] > 0 and c[1] > 0 else
                          "withdrawn" if g[1] <= 0 <= g[2] else
                          "withdrawn (gap negative)" if g[2] < 0 else "reduced, not resolved")
    return out


def main():
    run = Path(sys.argv[1])
    R = {}
    for d in ("d3", "d2", "d1"):
        for p in ("patho-r1-7b", "qwen2.5-vl-72b"):
            f = run / d / f"reader_mask_{p}.jsonl"
            if f.exists():
                R[f"{d}/{p}"] = cell(f, CLASSES[d])
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        tag = " (PRIMARY)" if k == PRIMARY else " (secondary)" if k == SECONDARY else ""
        print(f"\n== {k}{tag}  n={v['n_images']}")
        for arm, x in v["arms"].items():
            print(f"  {arm:5s} dec {x['decision'][0]:.3f}  trail strip {x['trail_strip'][0]:.3f}  mask {x['trail_mask'][0]:.3f}"
                  f"  gap_strip {x['gap_strip']}  gap_mask {x['gap_mask']}  mass<0.85 {x['reader_mass_mask_below_085']}")
        if "verdict" in v:
            print(f"  B − FX-L gap_mask {v['B_minus_FXL_gap_mask']}  FX-L − B trail_mask {v['FXL_minus_B_trail_mask']}"
                  f"  -> F17 {v['verdict']}")


if __name__ == "__main__":
    main()
