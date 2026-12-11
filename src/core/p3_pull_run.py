"""Option pull of the option-aware agent with a second image model (Qwen3-VL-32B)."""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_run
import v3_run

NEW = {"lingshu-32b": "lingshu-medical-mllm/Lingshu-32B", "qwen3-vl-32b": "Qwen/Qwen3-VL-32B-Instruct"}
for k, v in NEW.items():
    assert k not in confirm_run.PERCEIVERS
    confirm_run.PERCEIVERS[k] = v
assert v3_run.PERCEIVERS is confirm_run.PERCEIVERS
ARMS = ["B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["perceive", "decide"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--perceiver", required=True, choices=list(NEW))
    ap.add_argument("--data", required=True, nargs="+", choices=["d1", "d2", "d3", "n1", "n4"])
    ap.add_argument("--limit", type=int, help="smoke: first N images per class")
    ap.add_argument("--batch", type=int, default=confirm_run.BATCH)
    a = ap.parse_args()
    a.shard, a.subset72b = None, False
    if a.stage == "perceive" and a.perceiver == "qwen3-vl-32b":
        from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Q25
        from transformers import Qwen3VLForConditionalGeneration as Q3
        def load_q3(cls, *args, **kw):
            m = Q3.from_pretrained(*args, **kw)
            print("loaded class:", type(m).__name__, flush=True)
            return m
        Q25.from_pretrained = classmethod(load_q3)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| v3_run sha256:", hashlib.sha256(Path(v3_run.__file__).read_bytes()).hexdigest()[:16],
          "| perceiver:", a.perceiver, NEW[a.perceiver], flush=True)
    rc = 0
    for d in a.data:
        task, mdir, _ = v3_run.DATA[d]
        meta = json.loads((mdir / "manifest.json").read_text())
        items = confirm_run.select(meta["items"], a)
        out = a.out / d
        out.mkdir(parents=True, exist_ok=True)
        print(f"== {a.stage} {d} ({task}) images: {len(items)} arms: {ARMS}", flush=True)
        fn = v3_run.stage_perceive if a.stage == "perceive" else v3_run.stage_decide
        rc |= fn(a, meta, items, out, task, mdir, ARMS)
    return rc


if __name__ == "__main__":
    sys.exit(main())
