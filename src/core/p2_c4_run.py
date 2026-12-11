"""K sampled FX-L answers per image, decided and averaged (prereg_20261109_phase2_dev §4)."""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import PERCEIVERS, REASONER, SUBQ_MAX, SYSTEM_PROMPT, choices, pkey, question, select, sha, versions
from blind_pilot import DECIDE, QUERY_BODY, answer_text
import v3_run

PERCEIVER = "patho-r1-7b"
K, TEMPERATURE, TOP_P, TOP_K = 5, 0.7, 0.9, 0
SEED_BASE = 20261109


def seed_of(image_id):
    return (SEED_BASE + int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16)) % (2 ** 31)


def key(image_id, sq, k):
    return f"FXK|{image_id}|{sha(sq)}|{k}"


def patch_vision_attn(cap=16384):
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mq

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        L = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(L, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = mq.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        b = [int(x) for x in cu_seqlens.tolist()]
        chunks, s = [], 0
        for i in range(1, len(b)):
            if b[i] - b[s] > cap and i - 1 > s:
                chunks.append((s, i - 1)); s = i - 1
        chunks.append((s, len(b) - 1))
        outs = []
        for s, e in chunks:
            lo, hi = b[s], b[e]
            m = torch.zeros([1, hi - lo, hi - lo], device=q.device, dtype=torch.bool)
            for i in range(s + 1, e + 1):
                m[..., b[i - 1] - lo:b[i] - lo, b[i - 1] - lo:b[i] - lo] = True
            outs.append(F.scaled_dot_product_attention(q[None, :, lo:hi], k[None, :, lo:hi], v[None, :, lo:hi],
                                                       m, dropout_p=0.0)[0])
        o = torch.cat(outs, dim=1).transpose(0, 1).reshape(L, -1)
        return self.proj(o)

    mq.Qwen2_5_VLVisionSdpaAttention.forward = forward


def stage_perceive(a, meta, items, out, sqs, mdir):
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    if a.chunked_vision_attn:
        patch_vision_attn()
        print("chunked vision attention: on", flush=True)
    ckpt = PERCEIVERS[PERCEIVER]
    rec_path = out / f"perceive_{PERCEIVER}.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines()}
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype="auto", device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(ckpt)
    proc.tokenizer.padding_side = "left"
    print(f"{PERCEIVER} loaded in {time.time()-t0:.0f}s; {len(done)} samples already done", flush=True)
    f = rec_path.open("a")
    for n, it in enumerate(items):
        iid = it["id"]
        if all(key(iid, sq, k) in done for sq in sqs for k in range(1, K + 1)):
            continue
        img = Image.open(mdir / it["image"]).convert("RGB")
        texts = [proc.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUERY_BODY.format(q=sq)}]}],
            tokenize=False, add_generation_prompt=True) for sq in sqs]
        t = time.time()
        inp = proc(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt").to(model.device)
        torch.manual_seed(seed_of(iid))
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=SUBQ_MAX, do_sample=True, temperature=TEMPERATURE,
                               top_p=TOP_P, top_k=TOP_K, num_return_sequences=K)
        gen = o[:, inp.input_ids.shape[1]:]
        secs = round((time.time() - t) / gen.shape[0], 2)
        for i, sq in enumerate(sqs):
            for k in range(1, K + 1):
                g = gen[i * K + k - 1]
                kk = key(iid, sq, k)
                if kk in done:
                    continue
                n_tok = int((g != proc.tokenizer.pad_token_id).sum())
                f.write(json.dumps(dict(key=kk, perceiver=PERCEIVER, checkpoint=ckpt, arm="FX-L", k=k,
                                        image_id=iid, sq=sq, seed=seed_of(iid),
                                        output=proc.decode(g, skip_special_tokens=True).strip(),
                                        hit_max_tokens=n_tok >= SUBQ_MAX, secs=secs), ensure_ascii=False) + "\n")
                done.add(kk)
        f.flush()
        print(f"{PERCEIVER} {a.data} {n+1}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    f.close()
    print("DONE perceive", flush=True)


def stage_decide(a, meta, items, out, sqs):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = {}
    for l in (out / f"perceive_{PERCEIVER}.jsonl").read_text().splitlines():
        r = json.loads(l)
        P.setdefault(r["key"], r)
    print(f"{len(P)} sampled perceiver records", flush=True)
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    ids = [tok.encode(L, add_special_tokens=False) for L in "ABCD"]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    cpath = out / f"decide_cache_{PERCEIVER}.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}

    def probs(prompt):
        h = hashlib.sha256(prompt.encode()).hexdigest()
        if h not in cache:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                p = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            cache[h] = dict(p=[p[i].item() for i in ids[:4]], top=tok.decode([int(p.argmax())]))
        r = cache[h]
        return r["p"][:2], r["top"]

    q = question(meta)
    o = (out / f"decisions_{PERCEIVER}.jsonl").open("w")
    n_missing = 0
    for n, it in enumerate(items):
        iid = it["id"]
        evs = []
        for k in range(1, K + 1):
            rs = [P.get(key(iid, sq, k)) for sq in sqs]
            if not all(rs):
                break
            evs.append("\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, rs)))
        if len(evs) != K:
            n_missing += 1
            continue
        base = dict(id=iid, cls=it["cls"], slide=it["slide"], cond="real", perceiver=PERCEIVER)
        for pair, kind in versions(it, meta["classes"]):
            norm = []
            for k, e in enumerate(evs, 1):
                (pA, pB), top = probs(DECIDE.format(q=q, c="\n".join(choices(meta, pair)), e=e or "(empty)"))
                s = pA + pB
                norm.append(pA / s if s > 0 else 0.5)
                o.write(json.dumps(dict(**base, kind=kind, arm=f"FX-L#{k}", pair=pkey(pair), pA=pA, pB=pB,
                                        mass=s, top=top, ev_sha=hashlib.sha256(e.encode()).hexdigest()[:16])) + "\n")
            m = sum(norm) / K
            o.write(json.dumps(dict(**base, kind=kind, arm="FX-LxK", pair=pkey(pair), pA=m, pB=1 - m, mass=1.0,
                                    top=None, ev_sha=hashlib.sha256("\n\0".join(evs).encode()).hexdigest()[:16]))
                    + "\n")
        if (n + 1) % 20 == 0:
            print(f"{a.data} decide {n+1}/{len(items)}", flush=True)
    o.close()
    cpath.write_text(json.dumps(cache))
    print(f"DONE p2c4 decide {a.data}; images with missing samples: {n_missing}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["perceive", "decide"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, choices=["d1", "d2", "d3", "n1", "n4"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunked-vision-attn", action="store_true", help="see patch_vision_attn (d1, n1)")
    a = ap.parse_args()
    a.subset72b, a.shard = False, None
    task, mdir, _ = v3_run.DATA[a.data]
    meta = json.loads((mdir / "manifest.json").read_text())
    items = select(meta["items"], a)
    sqs = v3_run.fx_sets(task)["FX-L"]
    out = a.out / a.data
    out.mkdir(parents=True, exist_ok=True)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| v3_run sha256:", hashlib.sha256(Path(v3_run.__file__).read_bytes()).hexdigest()[:16],
          "| stage:", a.stage, "| data:", a.data, "| images:", len(items), "| sub-questions:", len(sqs),
          f"| K={K} T={TEMPERATURE} top_p={TOP_P} top_k={TOP_K}", flush=True)
    if a.stage == "perceive":
        stage_perceive(a, meta, items, out, sqs, mdir)
    else:
        stage_decide(a, meta, items, out, sqs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
