"""72B decision-model control: Qwen2.5-VL-72B as a text-only decision model."""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import choices, pkey, question, select, sha, versions
from blind_pilot import DECIDE, answer_text
from p2_c2_run import SRC, PERCEIVER
import v3_run

REASONER_RX = "Qwen/Qwen2.5-VL-72B-Instruct"
ARMS = ["B", "A", "FX-L"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, nargs="+", choices=list(SRC))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.subset72b, a.shard = False, None
    import torch
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(REASONER_RX)
    lm = Qwen2_5_VLForConditionalGeneration.from_pretrained(REASONER_RX, torch_dtype=torch.bfloat16,
                                                            device_map="auto").eval()
    print(f"reasoner loaded in {time.time()-t0:.0f}s; devices: {sorted(set(map(str, lm.hf_device_map.values())))}",
          flush=True)
    ids = [tok.encode(L, add_special_tokens=False) for L in "ABCD"]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    for ds in a.data:
        run_one(a, ds, tok, lm, ids)


def run_one(a, ds, tok, lm, ids):
    import torch
    task, mdir, _ = v3_run.DATA[ds]
    meta = json.loads((mdir / "manifest.json").read_text())
    items = select(meta["items"], a)
    src = SRC[ds]
    out = a.out / ds
    out.mkdir(parents=True, exist_ok=True)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| v3_run sha256:", hashlib.sha256(Path(v3_run.__file__).read_bytes()).hexdigest()[:16],
          "| reasoner:", REASONER_RX, "| data:", ds, "| images:", len(items), flush=True)

    P = {}
    srcs = sorted(src.glob(f"perceive_{PERCEIVER}*.jsonl"))
    if ds in ("d1", "d2"):
        srcs += sorted((v3_run.V1 / task).glob(f"perceive_{PERCEIVER}*.jsonl"))
    for pp in srcs:
        for l in pp.read_text().splitlines():
            r = json.loads(l)
            if r["arm"] == "BQ":
                continue
            P.setdefault(r["key"], r)
    print(f"{len(P)} perceiver records from {len(srcs)} files", flush=True)
    sqs = v3_run.fx_sets(task)["FX-L"]

    def fx_text(image_id):
        rs = [P.get(f"FX|{image_id}|{sha(sq)}") for sq in sqs]
        if not all(rs):
            return None
        return "\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, rs))

    cpath = out / "decide_cache_rx.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}

    def probs(prompt):
        h = hashlib.sha256(prompt.encode()).hexdigest()
        if h not in cache:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                p = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            cache[h] = dict(p=[p[i].item() for i in ids[:4]], top=tok.decode([int(p.argmax())]))
        r = cache[h]
        return r["p"][:2], r["top"]

    q = question(meta)
    o = (out / "decisions_rx.jsonl").open("w")
    n_missing, t1 = 0, time.time()
    for n, it in enumerate(items):
        iid = it["id"]
        a_rec, fx = P.get(f"A|{iid}"), fx_text(iid)
        if a_rec is None or fx is None:
            n_missing += 1
            continue
        for pair, kind in versions(it, meta["classes"]):
            ev = {"A": a_rec["output"], "FX-L": fx}
            b = P.get(f"B|{iid}|{pkey(pair)}")
            if b is None:
                n_missing += 1
            else:
                ev["B"] = b["output"]
            for arm in ARMS:
                if arm not in ev:
                    continue
                e = ev[arm]
                (pA, pB), top = probs(DECIDE.format(q=q, c="\n".join(choices(meta, pair)), e=e or "(empty)"))
                o.write(json.dumps(dict(id=iid, cls=it["cls"], slide=it["slide"], kind=kind, cond="real",
                                        perceiver=PERCEIVER, reasoner=REASONER_RX, arm=arm, pair=pkey(pair), pA=pA,
                                        pB=pB, mass=pA + pB, top=top,
                                        ev_sha=hashlib.sha256(e.encode()).hexdigest()[:16])) + "\n")
        o.flush()
        if (n + 1) % 10 == 0:
            cpath.write_text(json.dumps(cache))
            print(f"{ds} {n+1}/{len(items)}  {time.time()-t1:.0f}s  prompts {len(cache)}", flush=True)
    o.close()
    cpath.write_text(json.dumps(cache))
    print(f"DONE p2rx decide {ds}; missing evidence: {n_missing}; prompts {len(cache)}", flush=True)


if __name__ == "__main__":
    main()
