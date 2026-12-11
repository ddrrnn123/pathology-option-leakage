"""SICAPv2-train (D3) manifest (prereg_20261027_fixed_subq §2)."""
import json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_prep as cp
from xlsx_read import read_xlsx

SEED = 20261027
OUT = cp.ROOT / "data/splits/confirm_v2/sicapv2_d3"
TRAIN = cp.SICAP / "partition/Test/Train.xlsx"
if (OUT / "manifest.json").exists():
    sys.exit(f"{OUT} exists; not regenerated")

test_slides = {r["image_name"].split("_")[0] for r in read_xlsx(cp.SICAP / "partition/Test/Test.xlsx")}
train_slides = {r["image_name"].split("_")[0] for r in read_xlsx(TRAIN)}
overlap = test_slides & train_slides
print(f"test slides {len(test_slides)}, train slides {len(train_slides)}, overlap {len(overlap)}")
assert not overlap, overlap

cp.read_xlsx = lambda path: read_xlsx(TRAIN)
rng = random.Random(SEED)
(OUT / "images").mkdir(parents=True, exist_ok=True)
items = cp.assign(cp.prep_sicap(rng, OUT), "sicapv2", rng)
for it in items:
    it["subset_72b"] = True
items.sort(key=lambda i: i["id"])
v1 = json.loads((cp.OUT / "sicapv2/manifest.json").read_text())
assert not {i["source"] for i in items} & {i["source"] for i in v1["items"]}
meta = dict(dataset="sicapv2", organ="prostate", classes=cp.DATASETS["sicapv2"]["classes"],
            names=cp.DATASETS["sicapv2"]["names"], seed=SEED, source_partition=str(TRAIN), items=items)
(OUT / "manifest.json").write_text(json.dumps(meta, indent=1))
print("D3 images", len(items), "slides", len({i["slide"] for i in items}),
      {c: sum(i["cls"] == c for i in items) for c in meta["classes"]})
