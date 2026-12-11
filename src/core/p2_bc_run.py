"""Direct classification: 4-way letter probabilities over cyclic orders and D4 views, plus the grey prior."""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import PERCEIVERS, SYSTEM_PROMPT, choices, pkey, question, select, versions
from p2_c4_run import patch_vision_attn
import v3_run

PERCEIVER = "patho-r1-7b"
BODY = "Question: {q}\nChoices:\n{c}\n\nAnswer with the letter of the correct choice only."
LETTERS = "ABCD"
PREFILL = "Answer:"
VIEWS = ["id", "rot90", "rot180", "rot270", "flipLR", "flipTB", "transpose", "transverse"]
BATCH = 4


def view(img, v):
    from PIL import Image
    T = Image.Transpose
    ops = {"id": None, "rot90": T.ROTATE_90, "rot180": T.ROTATE_180, "rot270": T.ROTATE_270,
           "flipLR": T.FLIP_LEFT_RIGHT, "flipTB": T.FLIP_TOP_BOTTOM, "transpose": T.TRANSPOSE,
           "transverse": T.TRANSVERSE}
    return img if ops[v] is None else img.transpose(ops[v])


def orders(classes):
    return [classes[i:] + classes[:i] for i in range(len(classes))]


def bc_body(meta, order):
    return BODY.format(q=question(meta), c="\n".join(f"{L}. {meta['names'][c]}" for L, c in zip(LETTERS, order)))


def bd_body(meta, pair):
    return BODY.format(q=question(meta), c="\n".join(choices(meta, pair)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, nargs="+", choices=["d1", "d2", "d3", "n1", "n4"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.subset72b, a.shard = False, None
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
    print(f"{PERCEIVER} loaded in {time.time()-t0:.0f}s; chunked vision attention on", flush=True)

    for ds in a.data:
        task, mdir, _ = v3_run.DATA[ds]
        meta = json.loads((mdir / "manifest.json").read_text())
        items = select(meta["items"], a)
        out = a.out / ds
        out.mkdir(parents=True, exist_ok=True)
        print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
              "| data:", ds, "| images:", len(items), "| classes:", meta["classes"], "| views:", len(VIEWS), flush=True)
        rec_path = out / f"probs_{PERCEIVER}.jsonl"
        done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines()} if rec_path.exists() else set()
        f = rec_path.open("a")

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

        def jobs_for(iid, v, pairs):
            js = [(f"BC|{iid}|{v}|{oi}", bc_body(meta, o), dict(arm="BC", image_id=iid, view=v, order="|".join(o)))
                  for oi, o in enumerate(orders(meta["classes"]))]
            if v == "id":
                js += [(f"BD|{iid}|{pkey(pr)}", bd_body(meta, pr), dict(arm="BD", image_id=iid, view=v, pair=pkey(pr)))
                       for pr in pairs]
            return js

        from itertools import permutations
        size = Image.open(mdir / items[0]["image"]).size
        blank = Image.new("RGB", size, (128, 128, 128))
        for v in VIEWS:
            run(view(blank, v), jobs_for("__blank__", v, list(permutations(meta["classes"], 2))))
        print(f"{ds} blank done", flush=True)
        t1 = time.time()
        for n, it in enumerate(items):
            img = Image.open(mdir / it["image"]).convert("RGB")
            pairs = [pr for pr, _ in versions(it, meta["classes"])]
            for v in VIEWS:
                run(view(img, v), jobs_for(it["id"], v, pairs))
            if (n + 1) % 10 == 0 or n + 1 == len(items):
                print(f"{ds} {n+1}/{len(items)}  {time.time()-t1:.0f}s", flush=True)
        f.close()
        print(f"DONE p2bc {ds}", flush=True)


if __name__ == "__main__":
    main()
