"""Decide-only run: B, A, FX-L and the combined description FXA (prereg_20261109_phase2_dev §3)."""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import REASONER, ROOT, choices, pkey, question, select, sha, versions
from blind_pilot import DECIDE, answer_text
import v3_run

PERCEIVER = "patho-r1-7b"
SRC = {"d1": ROOT / "outputs/runs/v2_20261027T152026Z/d1", "d2": ROOT / "outputs/runs/v2_20261027T152026Z/d2",
       "d3": ROOT / "outputs/runs/v2_20261027T152026Z/d3",
       "n1": ROOT / "outputs/runs/v3_20261109T003159Z/n1", "n4": ROOT / "outputs/runs/v3_20261109T003159Z/n4"}
FXA_FMT = "Description of the image:\n{a}\n\nAnswers to fixed questions:\n{fx}"
FXAR_FMT = "Answers to fixed questions:\n{fx}\n\nDescription of the image:\n{a}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, choices=list(SRC))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.subset72b, a.shard = False, None
    task, mdir, _ = v3_run.DATA[a.data]
    meta = json.loads((mdir / "manifest.json").read_text())
    items = select(meta["items"], a)
    src = SRC[a.data]
    out = a.out / a.data
    out.mkdir(parents=True, exist_ok=False)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| v3_run sha256:", hashlib.sha256(Path(v3_run.__file__).read_bytes()).hexdigest()[:16],
          "| data:", a.data, "| images:", len(items), flush=True)

    P = {}
    srcs = sorted(src.glob(f"perceive_{PERCEIVER}*.jsonl"))
    if a.data in ("d1", "d2"):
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

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    ids = [tok.encode(L, add_special_tokens=False) for L in "ABCD"]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    old = json.loads((src / f"decide_cache_{PERCEIVER}.json").read_text())
    cache, n_hit, n_new = {}, 0, 0

    def probs(prompt):
        nonlocal n_hit, n_new
        h = hashlib.sha256(prompt.encode()).hexdigest()
        if h in old:
            cache[h] = old[h]; n_hit += 1
        elif h not in cache:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                p = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            cache[h] = dict(p=[p[i].item() for i in ids[:4]], top=tok.decode([int(p.argmax())]))
            n_new += 1
        r = cache[h]
        return r["p"][:2], r["top"]

    q = question(meta)
    o = (out / f"decisions_{PERCEIVER}.jsonl").open("w")
    n_missing = 0
    for n, it in enumerate(items):
        iid = it["id"]
        a_rec, fx = P.get(f"A|{iid}"), fx_text(iid)
        if a_rec is None or fx is None:
            n_missing += 1
            continue
        ev_img = {"A": a_rec["output"], "FX-L": fx,
                  "FXA": FXA_FMT.format(a=a_rec["output"], fx=fx), "FXA-r": FXAR_FMT.format(a=a_rec["output"], fx=fx)}
        for pair, kind in versions(it, meta["classes"]):
            ev = dict(ev_img)
            b = P.get(f"B|{iid}|{pkey(pair)}")
            if b is None:
                n_missing += 1
            else:
                ev["B"] = b["output"]
            for arm, e in ev.items():
                (pA, pB), top = probs(DECIDE.format(q=q, c="\n".join(choices(meta, pair)), e=e or "(empty)"))
                o.write(json.dumps(dict(id=iid, cls=it["cls"], slide=it["slide"], kind=kind, cond="real",
                                        perceiver=PERCEIVER, arm=arm, pair=pkey(pair), pA=pA, pB=pB, mass=pA + pB,
                                        top=top, ev_sha=hashlib.sha256(e.encode()).hexdigest()[:16])) + "\n")
        if (n + 1) % 20 == 0:
            print(f"{a.data} {n+1}/{len(items)} cache hit {n_hit} new {n_new}", flush=True)
    o.close()
    (out / f"decide_cache_{PERCEIVER}.json").write_text(json.dumps(cache))
    print(f"DONE p2c2 decide {a.data}; missing evidence: {n_missing}; cache hit {n_hit} new {n_new}", flush=True)


if __name__ == "__main__":
    main()
