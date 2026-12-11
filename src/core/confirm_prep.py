"""Item manifests for D1 (UniToPatho-test) and D2 (SICAPv2-test)."""
import os
import hashlib, json, random, re, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
from blind_prep import best_block, tissue_fraction, tile, ROI_PX, TILE, BLOCK, GRID
from xlsx_read import read_xlsx

SEED = 20261023
PER_CLASS = 28
OUT = ROOT / "data/splits/confirm"
UNITO = Path(os.environ.get("DATA_ROOT", "data/raw"), "UNITOPATHO")
SICAP = Path(os.environ.get("DATA_ROOT", "data/raw"), "SICAPv2_download/SICAPv2")

DATASETS = {
    "unitopatho": dict(
        organ="colorectal", classes=["NORM", "HP", "TA", "TVA"],
        names={"NORM": "Normal colonic mucosa", "HP": "Hyperplastic polyp",
               "TA": "Tubular adenoma", "TVA": "Tubulovillous adenoma"}),
    "sicapv2": dict(
        organ="prostate", classes=["NC", "G3", "G4", "G5"],
        names={"NC": "Benign prostatic tissue", "G3": "Prostatic adenocarcinoma, Gleason pattern 3",
               "G4": "Prostatic adenocarcinoma, Gleason pattern 4",
               "G5": "Prostatic adenocarcinoma, Gleason pattern 5"}),
}


def round_robin(by_slide, n, rng, ok=lambda chosen, cand: True):
    slides = sorted(by_slide)
    rng.shuffle(slides)
    for s in slides:
        rng.shuffle(by_slide[s])
    chosen, ptr = [], {s: 0 for s in slides}
    while len(chosen) < n:
        progressed = False
        for s in slides:
            while ptr[s] < len(by_slide[s]):
                cand = by_slide[s][ptr[s]]
                ptr[s] += 1
                if ok(chosen, (s, cand)):
                    chosen.append((s, cand))
                    progressed = True
                    break
            if len(chosen) == n:
                break
        if not progressed:
            raise RuntimeError(f"ran out of candidates at {len(chosen)}/{n}")
    return chosen


def blocks_ranked(roi_dir):
    span = ROI_PX - BLOCK
    starts = sorted({min(int(round(i * span / (GRID - 1) / 512)) * 512, (span // 512) * 512) for i in range(GRID)})
    out = []
    for y0 in starts:
        for x0 in starts:
            try:
                tiles = [[tile(roi_dir, x0 + dx, y0 + dy) for dx in (0, TILE)] for dy in (0, TILE)]
            except FileNotFoundError:
                continue
            canvas = Image.new("RGB", (BLOCK, BLOCK))
            for r, row in enumerate(tiles):
                for c, t in enumerate(row):
                    canvas.paste(t, (c * TILE, r * TILE))
            out.append((tissue_fraction(canvas), x0, y0, canvas))
    return sorted(out, key=lambda b: -b[0])


def prep_unitopatho(rng, out):
    test = set((UNITO / "test_wsi.txt").read_text().split("\n"))
    sub = {"NORM": ["NORM"], "HP": ["HP"], "TA": ["TA.LG", "TA.HG"], "TVA": ["TVA.LG", "TVA.HG"]}
    items = []
    for cls, sds in sub.items():
        by_slide = defaultdict(list)
        for sd in sds:
            for roi in sorted((UNITO / sd / "patches").iterdir()):
                s = roi.name.split(".ndpi")[0]
                if s in test:
                    by_slide[s].append((sd, roi))
        n_roi = sum(len(v) for v in by_slide.values())
        per_roi = 2 if cls == "HP" else 1
        chosen = round_robin(by_slide, PER_CLASS // per_roi, rng)
        for s, (sd, roi) in chosen:
            picked = []
            for tf, x0, y0, canvas in blocks_ranked(roi):
                if all(abs(x0 - px) >= BLOCK or abs(y0 - py) >= BLOCK for _, px, py, _ in picked):
                    picked.append((tf, x0, y0, canvas))
                if len(picked) == per_roi:
                    break
            assert len(picked) == per_roi, roi
            for tf, x0, y0, canvas in picked:
                iid = f"{cls}_{hashlib.sha256(f'{roi.name}|{x0}|{y0}'.encode()).hexdigest()[:10]}"
                canvas.resize((1024, 1024), Image.LANCZOS).save(out / "images" / f"{iid}.png")
                items.append(dict(id=iid, cls=cls, subclass=sd, slide=s, source=roi.name,
                                  block_xy=[x0, y0], tissue_fraction=round(tf, 3), image=f"images/{iid}.png"))
        print(f"unitopatho {cls}: {len(by_slide)} test slides, {n_roi} ROIs -> "
              f"{sum(i['cls'] == cls for i in items)} images", flush=True)
    return items


def prep_sicap(rng, out):
    rows = read_xlsx(SICAP / "partition/Test/Test.xlsx")
    by_cls = defaultdict(lambda: defaultdict(list))
    for r in rows:
        labs = [k for k in ("NC", "G3", "G4", "G5", "G4C") if float(r[k] or 0) > 0]
        if len(labs) != 1 or labs[0] == "G4C":
            continue
        img = Image.open(SICAP / "images" / r["image_name"]).convert("RGB")
        if tissue_fraction(img) < 0.5:
            continue
        if labs[0] != "NC":
            mk = np.asarray(Image.open(SICAP / "masks" / r["image_name"].replace(".jpg", ".png")))
            if (mk == {"G3": 3, "G4": 4, "G5": 5}[labs[0]]).mean() < 0.25:
                continue
        m = re.search(r"xini_(\d+)_yini_(\d+)", r["image_name"])
        by_cls[labs[0]][r["image_name"].split("_")[0]].append(
            (r["image_name"], int(m.group(1)), int(m.group(2)), r["image_name"].split("_Block_Region_")[1].split("_")[0]))

    def no_overlap(chosen, cand):
        s, (_, x, y, reg) = cand
        return all(not (cs == s and creg == reg and abs(cx - x) < 512 and abs(cy - y) < 512)
                   for cs, (_, cx, cy, creg) in chosen)

    items = []
    for cls in ("NC", "G3", "G4", "G5"):
        chosen = round_robin(by_cls[cls], PER_CLASS, rng, no_overlap)
        for s, (name, x, y, reg) in chosen:
            img = Image.open(SICAP / "images" / name).convert("RGB")
            iid = f"{cls}_{hashlib.sha256(name.encode()).hexdigest()[:10]}"
            img.save(out / "images" / f"{iid}.png")
            items.append(dict(id=iid, cls=cls, slide=s, source=name, size=list(img.size),
                              tissue_fraction=round(tissue_fraction(img), 3), image=f"images/{iid}.png"))
        print(f"sicapv2 {cls}: {len(by_cls[cls])} test slides, "
              f"{sum(len(v) for v in by_cls[cls].values())} single-label patches -> {PER_CLASS}", flush=True)
    return items


def assign(items, ds, rng):
    classes = DATASETS[ds]["classes"]
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["cls"]].append(it)
    for cls, its in by_cls.items():
        others = [c for c in classes if c != cls]
        removed_pairs = [(others[i], others[j]) for i in range(3) for j in range(i + 1, 3)]
        rng.shuffle(its)
        for k, it in enumerate(its):
            it["removed_pair"] = list(removed_pairs[k % 3])
            d = others[k % 3]
            pool = [o for o in by_cls[d] if o["slide"] != it["slide"]]
            sw = rng.choice(pool)
            it.update(swap_class=d, swap_id=sw["id"], swap_image=sw["image"])
    for cls, its in by_cls.items():
        for k, it in enumerate(sorted(its, key=lambda i: hashlib.sha256((i["id"] + str(SEED)).encode()).hexdigest())):
            it["subset_72b"] = k < PER_CLASS // 2
    return items


def main():
    only = sys.argv[1:] or ["unitopatho", "sicapv2"]
    for ds, fn in (("unitopatho", prep_unitopatho), ("sicapv2", prep_sicap)):
        if ds not in only:
            continue
        rng = random.Random(SEED)
        out = OUT / ds
        (out / "images").mkdir(parents=True, exist_ok=True)
        items = assign(fn(rng, out), ds, rng)
        items.sort(key=lambda i: i["id"])
        meta = dict(dataset=ds, organ=DATASETS[ds]["organ"], classes=DATASETS[ds]["classes"],
                    names=DATASETS[ds]["names"], seed=SEED, items=items)
        (out / "manifest.json").write_text(json.dumps(meta, indent=1))
        print(ds, "images", len(items), "slides", len({i["slide"] for i in items}),
              "72b subset", sum(i["subset_72b"] for i in items), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
