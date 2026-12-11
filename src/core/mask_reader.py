"""Masked-evidence control: re-read v2 evidence with term masking instead of sentence deletion."""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import READER, REASONER, ROOT, pkey, sha, strip_dx
from blind_pilot import answer_text
from mask_dx import mask_dx, residual
from v2_run import DATA, V1, fx_sets

V2 = ROOT / "outputs/runs/v2_20261027T152026Z"
CELLS = [f"{d}/{p}" for d in ("d3", "d2", "d1") for p in ("patho-r1-7b", "qwen2.5-vl-72b")]


def cell_evidence(cell, limit=None):
    d, perceiver = cell.split("/")
    task, mdir, _ = DATA[d]
    sets = fx_sets(task)
    P = {}
    srcs = sorted((V2 / d).glob(f"perceive_{perceiver}*.jsonl"))
    if d in ("d1", "d2"):
        srcs += sorted((V1 / task).glob(f"perceive_{perceiver}*.jsonl"))
        v1_queries = json.loads((V1 / task / "queries.json").read_text())
    for pp in srcs:
        for line in pp.read_text().splitlines():
            r = json.loads(line)
            if r["arm"] != "BQ":
                P.setdefault(r["key"], r)

    def qa(sqs, keyfn):
        rs = [P.get(keyfn(sq)) for sq in sqs]
        return None if not all(rs) else "\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, rs))

    def raw_for(arm, image_id, k):
        if arm == "B":
            return P[f"B|{image_id}|{k}"]["output"]
        if arm == "A":
            return P[f"A|{image_id}"]["output"]
        if arm == "FL":
            return qa(v1_queries[k]["queries"], lambda sq: f"FL|{image_id}|{sha(sq)}")
        return qa(sets[arm], lambda sq: f"FX|{image_id}|{sha(sq)}")

    per_cls = Counter()
    keep_ids = None
    recs = [json.loads(l) for l in open(V2 / d / f"decisions_{perceiver}.jsonl")]
    if limit:
        keep_ids = set()
        for r in recs:
            if r["cond"] == "real" and r["id"] not in keep_ids and per_cls[r["cls"]] < limit:
                keep_ids.add(r["id"])
                per_cls[r["cls"]] += 1
    for r in recs:
        if r["cond"] != "real" or (keep_ids is not None and r["id"] not in keep_ids):
            continue
        raw = raw_for(r["arm"], r["image_id"], r["pair"])
        assert raw is not None and len(strip_dx(raw, task)) == r["stripped_chars"], (cell, r["arm"], r["image_id"], r["pair"])
        yield r, raw, task


def audit(a):
    out = {}
    lines = []
    for cell in CELLS:
        n, chars_raw, chars_mask, chars_strip = Counter(), defaultdict(list), defaultdict(list), defaultdict(list)
        hits = defaultdict(Counter)
        shown = 0
        for r, raw, task in cell_evidence(cell):
            arm = r["arm"]
            m = mask_dx(raw, task)
            n[arm] += 1
            chars_raw[arm].append(len(raw))
            chars_mask[arm].append(len(m))
            chars_strip[arm].append(r["stripped_chars"])
            for h in residual(m, task):
                hits[arm][h.lower()] += 1
            if cell == "d3/patho-r1-7b" and arm == "B" and shown < 20 and r["kind"] == "truth" and r["pair"].startswith(r["cls"]):
                lines += [f"### {r['image_id']} ({r['cls']}), pair {r['pair']}", "", "RAW:", "", raw, "",
                          "MASKED:", "", m, "", "STRIPPED (v2 reader input):", "", strip_dx(raw, task), "", "---", ""]
                shown += 1
        med = lambda v: sorted(v)[len(v) // 2]
        out[cell] = {arm: dict(n=n[arm], median_chars_raw=med(chars_raw[arm]), median_chars_masked=med(chars_mask[arm]),
                               median_chars_stripped=med(chars_strip[arm]), residual=dict(hits[arm].most_common(10)))
                     for arm in n}
        print(cell, json.dumps(out[cell], indent=1), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audit.json").write_text(json.dumps(out, indent=1))
    (a.out / "audit_B_examples.md").write_text("# 20 masked B texts, D3 × Patho-R1\n\n" + "\n".join(lines))
    bad = {c: {arm: v["residual"] for arm, v in arms.items() if v["residual"]} for c, arms in out.items()}
    bad = {c: v for c, v in bad.items() if v}
    print("residuals:", json.dumps(bad, indent=1) if bad else "none")
    return 0


def read(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    letters = "ABCD"
    ids = [tok.encode(L, add_special_tokens=False) for L in letters]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    a.out.mkdir(parents=True, exist_ok=True)
    for cell in a.cells or CELLS:
        d, perceiver = cell.split("/")
        meta = json.loads((DATA[d][1] / "manifest.json").read_text())
        classes, organ = meta["classes"], meta["organ"]
        (a.out / d).mkdir(exist_ok=True)
        cpath = a.out / d / f"reader_cache_{perceiver}.json"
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
            return cache[h]["p"][:4]

        def reader(evidence):
            e = evidence or "(empty)"
            acc, mass = [0.0] * 4, []
            for order in (classes, classes[::-1]):
                opts = "\n".join(f"{letters[i]}. {meta['names'][c]}" for i, c in enumerate(order))
                p = probs(READER.format(organ=organ, e=e, opts=opts))
                mass.append(sum(p))
                for i, c in enumerate(order):
                    acc[classes.index(c)] += p[i] / max(sum(p), 1e-9) / 2
            return acc, min(mass)

        n = 0
        with open(a.out / d / f"reader_mask_{perceiver}.jsonl", "w") as o:
            for r, raw, task in cell_evidence(cell, a.limit):
                m = mask_dx(raw, task)
                q, mass = reader(m)
                o.write(json.dumps({k: r.get(k) for k in ("id", "cls", "slide", "kind", "arm", "cond", "image_id", "pair",
                                                          "pA", "pB", "implied", "stripped_chars")}
                                   | dict(implied_mask=q, reader_mass_mask=mass, masked_chars=len(m))) + "\n")
                n += 1
        cpath.write_text(json.dumps(cache))
        print(f"DONE {cell}: {n} records", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audit", "read"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cells", nargs="*", choices=CELLS)
    ap.add_argument("--limit", type=int, help="smoke: first N images per class")
    a = ap.parse_args()
    for f in ("mask_reader.py", "mask_dx.py", "confirm_run.py"):
        print(f, "sha256:", hashlib.sha256((ROOT / "src/core" / f).read_bytes()).hexdigest()[:16], flush=True)
    return {"audit": audit, "read": read}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
