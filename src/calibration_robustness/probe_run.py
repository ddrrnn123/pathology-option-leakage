"""Calibration robustness: CDC prompt on the extended probe images (GPU)."""
import argparse, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
from confirm_run import PERCEIVERS, SYSTEM_PROMPT
from p2_bc_run import BATCH, LETTERS, PERCEIVER, PREFILL, VIEWS, bc_body, orders, view
from p2_c4_run import patch_vision_attn
import v3_run

PNG = ROOT / "outputs/calibration_robustness/probes"
NEW = ["noise_s0", "noise_s1", "noise_s2", "noise_s3", "noise_s4", "dsmean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, nargs="+", choices=["d1", "d2", "d3", "n1", "n4"])
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    patch_vision_attn()
    ckpt = PERCEIVERS[PERCEIVER]
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype="auto", device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(ckpt)
    proc.tokenizer.padding_side = "left"
    ids = [proc.tokenizer.encode(" " + L, add_special_tokens=False) for L in LETTERS]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    print(f"{PERCEIVER} loaded in {time.time()-t0:.0f}s dtype {model.dtype}", flush=True)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], flush=True)

    for ds in a.data:
        task, mdir, _ = v3_run.DATA[ds]
        meta = json.loads((mdir / "manifest.json").read_text())
        out = a.out / ds
        out.mkdir(parents=True, exist_ok=True)
        rec_path = out / f"probes_{PERCEIVER}.jsonl"
        done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines()} if rec_path.exists() else set()
        f = rec_path.open("a")
        size = Image.open(mdir / meta["items"][0]["image"]).size

        def run(img, jobs):
            jobs = [j for j in jobs if j[0] not in done]
            for s in range(0, len(jobs), BATCH):
                chunk = jobs[s:s + BATCH]
                texts = [proc.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j[1]}]}],
                    tokenize=False, add_generation_prompt=True) + PREFILL for j in chunk]
                inp = proc(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    p = torch.softmax(model(**inp).logits[:, -1].float(), -1)
                for j, row in zip(chunk, p):
                    pr = [row[i].item() for i in ids]
                    f.write(json.dumps(dict(key=j[0], perceiver=PERCEIVER, checkpoint=ckpt, p=pr, mass=sum(pr),
                                            top=proc.tokenizer.decode([int(row.argmax())]), **j[2])) + "\n")
                    done.add(j[0])
            f.flush()

        bases = {"gray128": Image.new("RGB", size, (128, 128, 128))}
        for name in NEW:
            p = PNG / f"{ds}_{name}.png"
            im = Image.open(p).convert("RGB")
            assert im.size == size, (ds, name, im.size, size)
            bases[name] = im
            print(ds, name, "sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16], flush=True)
        for name, base in bases.items():
            iid = f"__probe_{name}__"
            for v in VIEWS:
                run(view(base, v), [(f"BC|{iid}|{v}|{oi}", bc_body(meta, o), dict(arm="BC", image_id=iid, view=v, order="|".join(o)))
                                    for oi, o in enumerate(orders(meta["classes"]))])
            print(f"{ds} probe {name} done {time.time()-t0:.0f}s", flush=True)
        f.close()
        print(f"DONE probes {ds}", flush=True)


if __name__ == "__main__":
    main()
