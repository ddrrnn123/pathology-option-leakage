"""Held-out test run on CRC-HGD and Databiox; every stage calls the dev code."""
import argparse, hashlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_tasks
import confirm_run
import v3_run

DATA = ["n5", "n6"]
ARMS = ["B", "A", "FX-L"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["perceive", "decide4b", "bc", "rx"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    print("p4_test_run sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| v4_tasks sha256:", hashlib.sha256(Path(v4_tasks.__file__).read_bytes()).hexdigest()[:16],
          "| fx_sets sha256:", hashlib.sha256(v4_tasks.FX4_PATH.read_bytes()).hexdigest()[:16], flush=True)
    lim = ["--limit", str(a.limit)] if a.limit else []
    if a.stage in ("perceive", "decide4b"):
        import json
        a.perceiver, a.shard, a.subset72b, a.batch = "patho-r1-7b", None, False, confirm_run.BATCH
        a.data = None
        rc = 0
        for d in DATA:
            a.data = d
            task, mdir, _ = v3_run.DATA[d]
            meta = json.loads((mdir / "manifest.json").read_text())
            items = confirm_run.select(meta["items"], a)
            out = a.out / d
            out.mkdir(parents=True, exist_ok=True)
            print(f"== {a.stage} {d} images {len(items)} arms {ARMS}", flush=True)
            fn = v3_run.stage_perceive if a.stage == "perceive" else v3_run.stage_decide
            rc |= fn(a, meta, items, out, task, mdir, ARMS)
        return rc
    if a.stage == "bc":
        import p2_bc_run
        orig = argparse.ArgumentParser.add_argument

        def add_argument(self, *args, **kw):
            if args and args[0] == "--data":
                kw.pop("choices", None)
            return orig(self, *args, **kw)
        argparse.ArgumentParser.add_argument = add_argument
        sys.argv = ["p2_bc_run.py", "--out", str(a.out), "--data", *DATA, *lim]
        return p2_bc_run.main()
    if a.stage == "rx":
        import p2_c2_run
        import p2_rx_run
        for d in DATA:
            p2_c2_run.SRC[d] = a.out / d
        assert p2_rx_run.SRC is p2_c2_run.SRC
        sys.argv = ["p2_rx_run.py", "--out", str(a.out / "rx"), "--data", *DATA, *lim]
        return p2_rx_run.main()


if __name__ == "__main__":
    sys.exit(main())
