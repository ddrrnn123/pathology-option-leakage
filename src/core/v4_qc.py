"""Label-blind image QC for the test sets (prereg_20261111_test_n5n6 §9, deviation 2)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEV = {"d1": ROOT / "data/splits/confirm/unitopatho", "d2": ROOT / "data/splits/confirm/sicapv2",
       "d3": ROOT / "data/splits/confirm_v2/sicapv2_d3", "n1": ROOT / "data/splits/confirm_v3/n1", "n4": ROOT / "data/splits/confirm_v3/n4"}
TEST = {"n5": ROOT / "data/splits/test_v4/n5", "n6": ROOT / "data/splits/test_v4/n6"}
THR = ROOT / "data/splits/test_v4/qc_thresholds.json"
SAT, MIN_TISSUE = 0.08, 0.5


def metrics(path):
    img = Image.open(path).convert("RGB")
    s = 512 / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float64) / 255.0
    tissue = float((hsv[..., 1] > SAT).mean())
    g = np.asarray(img.convert("L"), dtype=np.float64)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return dict(tissue=round(tissue, 4), sharpness=round(float(lap.var()), 2))


def run(dirs):
    out = {}
    for ds, d in dirs.items():
        meta = json.loads((d / "manifest.json").read_text())
        out[ds] = {it["id"]: metrics(d / it["image"]) for it in meta["items"]}
    return out


def main():
    stage = sys.argv[1]
    if stage == "dev":
        m = run(DEV)
        allv = [v for ds in m.values() for v in ds.values()]
        thr = dict(min_tissue=MIN_TISSUE, sat=SAT, min_sharpness=min(v["sharpness"] for v in allv),
                   dev_summary={ds: dict(n=len(v), tissue_min=min(x["tissue"] for x in v.values()),
                                         tissue_lt_05=sum(x["tissue"] < MIN_TISSUE for x in v.values()),
                                         sharp_min=min(x["sharpness"] for x in v.values()),
                                         sharp_median=float(np.median([x["sharpness"] for x in v.values()])))
                                for ds, v in m.items()})
        assert not THR.exists(), f"{THR} exists; thresholds are not recomputed"
        THR.write_text(json.dumps(thr, indent=1))
        print(json.dumps(thr, indent=1))
    elif stage == "test":
        thr = json.loads(THR.read_text())
        m = run(TEST)
        for ds, v in m.items():
            drop = {i: x for i, x in v.items() if x["tissue"] < thr["min_tissue"] or x["sharpness"] < thr["min_sharpness"]}
            (TEST[ds] / "qc.json").write_text(json.dumps(dict(thresholds=thr, images=v), indent=1))
            (TEST[ds] / "qc_dropped.txt").write_text("".join(f"{i}  {x}\n" for i, x in sorted(drop.items())))
            print(ds, "n", len(v), "dropped", len(drop), sorted(drop.items())[:10],
                  "tissue_min", min(x["tissue"] for x in v.values()),
                  "sharp_min", min(x["sharpness"] for x in v.values()),
                  "sharp_median", float(np.median([x["sharpness"] for x in v.values()])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
