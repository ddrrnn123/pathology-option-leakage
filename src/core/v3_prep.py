"""Manifests for UniToPatho-train (N1) and LungHist700 (N4) (prereg_20261108_survey §2)."""
import os
import csv, hashlib, json, random, subprocess, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_prep as cp
import numpy as np
from skimage.color import rgb2hed

SEED = 20261108
PER_CLASS = 40
OUT = cp.ROOT / "data/splits/confirm_v3"
LUNG = Path(os.environ.get("DATA_ROOT", "data/raw"), "LungHist700")

DATASETS = {
    "n1": dict(organ="colorectal", classes=["TA-LG", "TA-HG", "TVA-LG", "TVA-HG"],
               names={"TA-LG": "Tubular adenoma with low-grade dysplasia",
                      "TA-HG": "Tubular adenoma with high-grade dysplasia",
                      "TVA-LG": "Tubulovillous adenoma with low-grade dysplasia",
                      "TVA-HG": "Tubulovillous adenoma with high-grade dysplasia"}),
    "n4": dict(organ="lung", classes=["aca_bd", "aca_pd", "scc_bd", "scc_pd"],
               names={"aca_bd": "Well-differentiated adenocarcinoma",
                      "aca_pd": "Poorly differentiated adenocarcinoma",
                      "scc_bd": "Well-differentiated squamous cell carcinoma",
                      "scc_pd": "Poorly differentiated squamous cell carcinoma"}),
}


BLOCK_RULE = "max_tissue (v1)"
MIN_TISSUE = 0.5


def hematoxylin(img):
    a = np.asarray(img.resize((512, 512))) / 255.0
    return float(rgb2hed(a)[..., 0].mean())


def pick_block(blocks):
    ok = [b for b in blocks if b[0] >= MIN_TISSUE]
    if not ok:
        return (*blocks[0], hematoxylin(blocks[0][3]))
    scored = [(hematoxylin(b[3]), b) for b in ok]
    hem, b = max(scored, key=lambda s: s[0])
    return (*b, hem)


def prep_n1(rng, out):
    train = {s for s in (cp.UNITO / "train_wsi.txt").read_text().split("\n") if s}
    test = {s for s in (cp.UNITO / "test_wsi.txt").read_text().split("\n") if s}
    assert not train & test
    pilot = {it["roi"] for it in json.loads((cp.ROOT / "data/unitopatho_pilot/manifest.json").read_text())}
    items = []
    for cls in DATASETS["n1"]["classes"]:
        sd = cls.replace("-", ".")
        by_slide = defaultdict(list)
        n_pilot = 0
        for roi in sorted((cp.UNITO / sd / "patches").iterdir()):
            s = roi.name.split(".ndpi")[0]
            if s not in train:
                continue
            if roi.name in pilot:
                n_pilot += 1
                continue
            by_slide[s].append(roi)
        for s, roi in cp.round_robin(by_slide, PER_CLASS, rng):
            tf, x0, y0, canvas = cp.blocks_ranked(roi)[0]
            hem = hematoxylin(canvas)
            iid = f"{cls}_{hashlib.sha256(f'{roi.name}|{x0}|{y0}'.encode()).hexdigest()[:10]}"
            canvas.resize((1024, 1024), Image.LANCZOS).save(out / "images" / f"{iid}.png")
            items.append(dict(id=iid, cls=cls, subclass=sd, slide=s, source=roi.name, block_xy=[x0, y0],
                              tissue_fraction=round(tf, 3), hematoxylin=round(hem, 4), block_rule=BLOCK_RULE,
                              image=f"images/{iid}.png"))
        print(f"n1 {cls}: {len(by_slide)} train slides, {sum(map(len, by_slide.values()))} ROIs "
              f"({n_pilot} pilot ROIs excluded) -> {PER_CLASS}", flush=True)
    return items


def prep_n4(rng, out):
    src = LUNG / "extracted/data"
    if not src.exists():
        (LUNG / "extracted").mkdir(exist_ok=True)
        subprocess.run(["bsdtar", "-xf", str(LUNG / "LungHist700.rar"), "-C", str(LUNG / "extracted")], check=True)
    rows = list(csv.DictReader(open(src / "data.csv")))
    items = []
    for cls in DATASETS["n4"]["classes"]:
        sup, sub = cls.split("_")
        for res in ("20x", "40x"):
            by_pat = defaultdict(list)
            for r in rows:
                if r["superclass"] == sup and r["subclass"] == sub and r["resolution"] == res:
                    f = src / "images" / cls / f"{cls}_{res}_{r['image_id']}.jpg"
                    assert f.exists(), f
                    by_pat[r["patient_id"]].append(f)
            for pat, f in cp.round_robin(by_pat, PER_CLASS // 2, rng):
                img = Image.open(f).convert("RGB")
                w, h = img.size
                s = 1024 / max(w, h)
                iid = f"{cls}_{hashlib.sha256(f.name.encode()).hexdigest()[:10]}"
                img.resize((round(w * s), round(h * s)), Image.LANCZOS).save(out / "images" / f"{iid}.png")
                items.append(dict(id=iid, cls=cls, slide=f"P{pat}", patient=pat, magnification=res,
                                  source=f.name, size_orig=[w, h], image=f"images/{iid}.png"))
            print(f"n4 {cls} {res}: {len(by_pat)} patients, {sum(map(len, by_pat.values()))} images -> "
                  f"{PER_CLASS // 2}", flush=True)
    return items


def contact_sheets(items, classes, out, rng):
    for cls in classes:
        its = sorted((i for i in items if i["cls"] == cls), key=lambda i: i["id"])
        pick = rng.sample(its, 8)
        th = [Image.open(out / i["image"]).convert("RGB") for i in pick]
        th = [t.resize((384, round(384 * t.height / t.width))) for t in th]
        hmax = max(t.height for t in th)
        sheet = Image.new("RGB", (4 * 384, 2 * hmax), "white")
        for k, t in enumerate(th):
            sheet.paste(t, ((k % 4) * 384, (k // 4) * hmax))
        sheet.save(out / f"contact_{cls}.jpg", quality=90)
        (out / f"contact_{cls}.txt").write_text("\n".join(i["id"] + "  " + i["source"] for i in pick) + "\n")


def main():
    for ds in sys.argv[1:]:
        out = OUT / ds
        if (out / "manifest.json").exists():
            print(f"{out} exists; not regenerated")
            continue
        (out / "images").mkdir(parents=True, exist_ok=True)
        rng = random.Random(SEED)
        cp.DATASETS[ds] = DATASETS[ds]
        items = cp.assign({"n1": prep_n1, "n4": prep_n4}[ds](rng, out), ds, rng)
        for it in items:
            it["subset_72b"] = False
        items.sort(key=lambda i: i["id"])
        meta = dict(dataset=ds, organ=DATASETS[ds]["organ"], classes=DATASETS[ds]["classes"],
                    names=DATASETS[ds]["names"], seed=SEED, items=items)
        (out / "manifest.json").write_text(json.dumps(meta, indent=1))
        contact_sheets(items, DATASETS[ds]["classes"], out, random.Random(SEED + 1))
        print(ds, "images", len(items), "clusters", len({i["slide"] for i in items}),
              {c: len({i["slide"] for i in items if i["cls"] == c}) for c in DATASETS[ds]["classes"]}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
