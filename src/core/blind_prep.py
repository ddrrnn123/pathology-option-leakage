"""Blind-perception pilot: item manifest from UniToPatho."""
import os
import hashlib, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("DATA_ROOT", "data/raw"), "UNITOPATHO")
OUT = ROOT / "data/splits/unitopatho_pilot"
SEED = 20261022
PER_CLASS, MAX_PER_SLIDE = 30, 5
CLASSES = {"NORM": ["NORM"], "HP": ["HP"], "TA": ["TA.LG", "TA.HG"], "TVA": ["TVA.LG", "TVA.HG"]}
NAMES = {"NORM": "Normal colonic mucosa", "HP": "Hyperplastic polyp",
         "TA": "Tubular adenoma", "TVA": "Tubulovillous adenoma"}
QUESTION = "This is an H&E-stained image of a colorectal biopsy. What is the most likely diagnosis?"
ROI_PX, TILE, BLOCK, GRID = 15855, 1024, 2048, 5


def tissue_fraction(img):
    hsv = np.asarray(img.convert("HSV").resize((256, 256)))
    return float(((hsv[..., 1] > 38) & (hsv[..., 2] < 230)).mean())


def tile(roi_dir, x, y):
    return Image.open(roi_dir / f"p_x{x}_y{y}.png").convert("RGB")


def best_block(roi_dir):
    span = ROI_PX - BLOCK
    starts = sorted({min(int(round(i * span / (GRID - 1) / 512)) * 512, (span // 512) * 512) for i in range(GRID)})
    best = None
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
            tf = tissue_fraction(canvas)
            if best is None or tf > best[0]:
                best = (tf, x0, y0, canvas)
    return best


def main():
    train = set((SRC / "train_wsi.txt").read_text().split("\n"))
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)

    items = []
    for cls, subdirs in CLASSES.items():
        by_slide = defaultdict(list)
        for sd in subdirs:
            for roi in sorted((SRC / sd / "patches").iterdir()):
                slide = roi.name.split(".ndpi")[0]
                if slide in train:
                    by_slide[slide].append((sd, roi))
        slides = sorted(by_slide)
        rng.shuffle(slides)
        for s in slides:
            rng.shuffle(by_slide[s])
        chosen, rnd = [], 0
        while len(chosen) < PER_CLASS and rnd < MAX_PER_SLIDE:
            for s in slides:
                if rnd < len(by_slide[s]) and len(chosen) < PER_CLASS:
                    chosen.append((s, *by_slide[s][rnd]))
            rnd += 1
        assert len(chosen) == PER_CLASS, (cls, len(chosen))
        for s, sd, roi in chosen:
            tf, x0, y0, canvas = best_block(roi)
            iid = f"{cls}_{hashlib.sha256(roi.name.encode()).hexdigest()[:10]}"
            canvas.resize((1024, 1024), Image.LANCZOS).save(OUT / "images" / f"{iid}.png")
            items.append(dict(id=iid, cls=cls, subclass=sd, slide=s, roi=roi.name,
                              block_xy=[x0, y0], tissue_fraction=round(tf, 3),
                              image=f"images/{iid}.png"))
        print(cls, "slides", len(slides), "items", len(chosen),
              "min tissue", min(i["tissue_fraction"] for i in items if i["cls"] == cls), flush=True)

    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["cls"]].append(it)
    for cls, its in by_cls.items():
        others = [c for c in CLASSES if c != cls]
        k = PER_CLASS // len(others)
        slots = [(o, pos) for o in others for pos in ["A"] * (k // 2) + ["B"] * (k - k // 2)]
        rng.shuffle(slots)
        for it, (d, pos) in zip(its, slots):
            opts = [cls, d] if pos == "A" else [d, cls]
            it.update(distractor=d, truth_letter=pos, options=opts, question=QUESTION,
                      choices=[f"A. {NAMES[opts[0]]}", f"B. {NAMES[opts[1]]}"])
            pool = [o for o in by_cls[d] if o["slide"] != it["slide"]]
            sw = rng.choice(pool)
            it.update(swap_id=sw["id"], swap_image=sw["image"],
                      swap_truth_letter="B" if pos == "A" else "A")

    items.sort(key=lambda i: i["id"])
    (OUT / "manifest.json").write_text(json.dumps(items, indent=1))
    pairs = defaultdict(int)
    for it in items:
        pairs[(it["cls"], it["distractor"], it["truth_letter"])] += 1
    print("items", len(items), "truth=A", sum(i["truth_letter"] == "A" for i in items))
    print("pairs", dict(sorted(pairs.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
