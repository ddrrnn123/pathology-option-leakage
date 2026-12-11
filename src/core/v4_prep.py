"""Manifests for the test sets CRC-HGD (10x) and Databiox (20x) (prereg_20261111_test_n5n6 §2)."""
import os
import hashlib, json, random, re, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_prep as cp
from v4_tasks import DATASETS, V4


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

SEED = 20261108
PER_CLASS = 40
SRC = {"n5": (Path(os.environ.get("DATA_ROOT", "data/raw"), "CRC_HGD/extracted"), "10x",
              {"CRC_Grade__1__Well_Diff": "G1", "CRC_Grade__2__Mod_Diff": "G2", "CRC_Grade__3__Poorly_Diff": "G3"}),
       "n6": (Path(os.environ.get("DATA_ROOT", "data/raw"), "Databiox_IDC/extracted"), "20x",
              {"BC_IDC_Grade_1": "G1", "BC_IDC_Grade_2": "G2", "BC_IDC_Grade_3": "G3"})}
NAME = re.compile(r"_+(\d+)_(\d+x)_\d+\.+jpe?g$", re.I)


def candidates(ds):
    root, mag, dirs = SRC[ds]
    by = {c: defaultdict(list) for c in dirs.values()}
    dropped = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        m = NAME.search(f.name)
        in_dir = f.parent.name == mag and f.parent.parent.name in dirs
        if not in_dir:
            if m and m.group(2) == mag:
                dropped.append(f"name says {mag}, directory {f.parent.parent.name}/{f.parent.name}: {f.name}")
            continue
        if not m or m.group(2) != mag:
            dropped.append(f"in {mag} directory, name does not parse as {mag}: {f.name}")
            continue
        by[dirs[f.parent.parent.name]][m.group(1)].append(f)
    return by, dropped


def assign3(items, classes, rng):
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["cls"]].append(it)
    for cls, its in by_cls.items():
        others = [c for c in classes if c != cls]
        rng.shuffle(its)
        for k, it in enumerate(its):
            it["removed_pair"] = list(others) if k % 2 == 0 else list(others[::-1])
            d = others[k % 2]
            pool = [o for o in by_cls[d] if o["slide"] != it["slide"]]
            sw = rng.choice(pool)
            it.update(swap_class=d, swap_id=sw["id"], swap_image=sw["image"], subset_72b=False)
    return items


def main():
    for ds in sys.argv[1:]:
        out = V4 / ds
        if (out / "manifest.json").exists():
            print(f"{out} exists; not regenerated"); continue
        (out / "images").mkdir(parents=True, exist_ok=True)
        rng = random.Random(SEED)
        classes = DATASETS[ds]["classes"]
        by, dropped = candidates(ds)
        (out / "dropped.txt").write_text("\n".join(dropped) + "\n")
        items = []
        for cls in classes:
            print(f"{ds} {cls}: {len(by[cls])} specimens, {sum(map(len, by[cls].values()))} images -> {PER_CLASS}",
                  flush=True)
            for spec, f in cp.round_robin(by[cls], PER_CLASS, rng):
                img = Image.open(f).convert("RGB")
                w, h = img.size
                s = 1024 / max(w, h)
                iid = f"{cls}_{hashlib.sha256(f.name.encode()).hexdigest()[:10]}"
                assert not (out / "images" / f"{iid}.png").exists(), iid
                img.resize((round(w * s), round(h * s)), Image.LANCZOS).save(out / "images" / f"{iid}.png")
                items.append(dict(id=iid, cls=cls, slide=f"S{spec}", specimen=spec, magnification=SRC[ds][1],
                                  source=str(f.relative_to(SRC[ds][0])), size_orig=[w, h], image=f"images/{iid}.png"))
        items = assign3(items, classes, rng)
        items.sort(key=lambda i: i["id"])
        meta = dict(dataset=ds, organ=DATASETS[ds]["organ"], classes=classes, names=DATASETS[ds]["names"],
                    seed=SEED, items=items)
        (out / "manifest.json").write_text(json.dumps(meta, indent=1))
        contact_sheets(items, classes, out, random.Random(SEED + 1))
        print(ds, "images", len(items), "clusters", len({i["slide"] for i in items}),
              {c: len({i["slide"] for i in items if i["cls"] == c}) for c in classes},
              "dropped", len(dropped), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
