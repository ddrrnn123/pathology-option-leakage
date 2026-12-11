"""Option-aware agent, image-description agent and FX-L on N1 and N4 (prereg_20261108_survey)."""
import argparse, hashlib, json, sys, time
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import (BATCH, DX, HISTO, LONG_MAX, PERCEIVERS, READER, REASONER, ROOT, SUBQ_MAX,
                         SYSTEM_PROMPT, build_body, choices, pkey, question, select, sha, strip_dx, versions)
from blind_pilot import QUERY_BODY, DECIDE, answer_text, parse_choice
from v3_tasks import TASKS as V3_TASKS, V3

DATA = {
    "d1": ("unitopatho", ROOT / "data/splits/confirm/unitopatho", ["FX-L", "FX-G"]),
    "d2": ("sicapv2", ROOT / "data/splits/confirm/sicapv2", ["FX-L", "FX-G"]),
    "d3": ("sicapv2", ROOT / "data/splits/confirm_v2/sicapv2_d3", ["B", "A", "FX-L", "FX-G"]),
}
V1 = ROOT / "outputs/runs/confirm_20261023T081336Z"
DATA.update(V3_TASKS)
FX = json.loads((ROOT / "data/splits/confirm_v2/fx_sets.json").read_text())
FX3_PATH = V3 / "fx_sets.json"


def fx_sets(task):
    if task in V3_TASKS:
        fx3 = json.loads(FX3_PATH.read_text())
        return {"FX-L": fx3[task]["FX-L"]["queries"]}
    return {arm: FX[task][arm]["queries"] for arm in ("FX-L", "FX-G")}


def stage_perceive(a, meta, items, out, task, mdir, arms):
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    sets = fx_sets(task)
    ckpt = PERCEIVERS[a.perceiver]
    rec_path = out / f"perceive_{a.perceiver}{'_s' + a.shard.replace('/', 'of') if a.shard else ''}.jsonl"
    done = set()
    for p in out.glob(f"perceive_{a.perceiver}*.jsonl"):
        done |= {json.loads(l)["key"] for l in p.read_text().splitlines()}
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype="auto", device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(ckpt)
    proc.tokenizer.padding_side = "left"
    print(f"{a.perceiver} loaded in {time.time()-t0:.0f}s; {len(done)} calls already done", flush=True)
    f = rec_path.open("a")
    q = question(meta)

    def run(img, image_id, jobs):
        todo = [j for j in jobs if j[0] not in done]
        for mx in sorted({j[3] for j in todo}):
            group = [j for j in todo if j[3] == mx]
            for s in range(0, len(group), a.batch):
                chunk = group[s:s + a.batch]
                texts = [proc.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j[2]}]}],
                    tokenize=False, add_generation_prompt=True) for j in chunk]
                t = time.time()
                inp = proc(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    o = model.generate(**inp, max_new_tokens=mx, do_sample=False)
                gen = o[:, inp.input_ids.shape[1]:]
                for j, g in zip(chunk, gen):
                    n_tok = int((g != proc.tokenizer.pad_token_id).sum())
                    f.write(json.dumps(dict(key=j[0], perceiver=a.perceiver, checkpoint=ckpt, arm=j[1],
                                            image_id=image_id, body=j[2],
                                            output=proc.decode(g, skip_special_tokens=True).strip(),
                                            hit_max_tokens=n_tok >= mx,
                                            secs=round((time.time() - t) / len(chunk), 2), **j[4]),
                                       ensure_ascii=False) + "\n")
                    done.add(j[0])
                f.flush()

    def jobs_for(image_id, pairs):
        js = []
        if "A" in arms:
            js.append((f"A|{image_id}", "A", build_body(), LONG_MAX, {}))
        if "B" in arms:
            for pair in pairs:
                js.append((f"B|{image_id}|{pkey(pair)}", "B", build_body(q, choices(meta, pair)), LONG_MAX,
                           dict(pair=pkey(pair))))
        for arm in sets:
            for sq in sets[arm]:
                js.append((f"FX|{image_id}|{sha(sq)}", arm, QUERY_BODY.format(q=sq), SUBQ_MAX, dict(sq=sq)))
        seen, uniq = set(), []
        for j in js:
            if j[0] not in seen:
                seen.add(j[0])
                uniq.append(j)
        return uniq

    if not a.shard or a.shard.startswith("0/"):
        size = Image.open(mdir / items[0]["image"]).size
        blank = Image.new("RGB", size, (128, 128, 128))
        run(blank, "__blank__", jobs_for("__blank__", list(permutations(meta["classes"], 2))))
        print("blank done", flush=True)
    for n, it in enumerate(items):
        img = Image.open(mdir / it["image"]).convert("RGB")
        run(img, it["id"], jobs_for(it["id"], [p for p, _ in versions(it, meta["classes"])]))
        print(f"{a.perceiver} {a.data} {n+1}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    f.close()
    print("DONE perceive", flush=True)
    return 0


def stage_decide(a, meta, items, out, task, mdir, arms):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sets = fx_sets(task)
    P = {}
    srcs = sorted(out.glob(f"perceive_{a.perceiver}*.jsonl"))
    if a.data in ("d1", "d2"):
        srcs += sorted((V1 / task).glob(f"perceive_{a.perceiver}*.jsonl"))
        v1_queries = json.loads((V1 / task / "queries.json").read_text())
    for pp in srcs:
        for l in pp.read_text().splitlines():
            r = json.loads(l)
            if r["arm"] == "BQ":
                continue
            P.setdefault(r["key"], r)
    print(f"{len(P)} perceiver records from {len(srcs)} files", flush=True)

    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    letters = "ABCD"
    ids = [tok.encode(L, add_special_tokens=False) for L in letters]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    cpath = out / f"decide_cache_{a.perceiver}.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}

    def probs(prompt, n):
        h = hashlib.sha256(prompt.encode()).hexdigest()
        if h not in cache:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                p = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            cache[h] = dict(p=[p[i].item() for i in ids[:4]], top=tok.decode([int(p.argmax())]))
        r = cache[h]
        return r["p"][:n], r["top"]

    classes, organ, q = meta["classes"], meta["organ"], question(meta)

    def reader(evidence):
        e = evidence or "(empty)"
        acc, mass = [0.0] * 4, []
        for order in (classes, classes[::-1]):
            opts = "\n".join(f"{letters[i]}. {meta['names'][c]}" for i, c in enumerate(order))
            p, _ = probs(READER.format(organ=organ, e=e, opts=opts), 4)
            mass.append(sum(p))
            for i, c in enumerate(order):
                acc[classes.index(c)] += p[i] / max(sum(p), 1e-9) / 2
        return acc, min(mass)

    def decide(pair, evidence):
        p, top = probs(DECIDE.format(q=q, c="\n".join(choices(meta, pair)), e=evidence or "(empty)"), 2)
        return dict(pA=p[0], pB=p[1], mass=p[0] + p[1], top=top)

    def qa(image_id, sqs, keyfn):
        rs = [P.get(keyfn(sq, i)) for i, sq in enumerate(sqs)]
        if not all(rs):
            return None
        return "\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, rs))

    def evid(image_id, pair):
        k = pkey(pair)
        ev = {}
        b = P.get(f"B|{image_id}|{k}")
        if b:
            ev["B"] = (b["output"], parse_choice(b["output"]))
        d = P.get(f"A|{image_id}")
        if d:
            ev["A"] = (d["output"], None)
        if a.data in ("d1", "d2"):
            t = qa(image_id, v1_queries[k]["queries"], lambda sq, i: f"FL|{image_id}|{sha(sq)}")
            if t:
                ev["FL"] = (t, None)
        for arm in sets:
            t = qa(image_id, sets[arm], lambda sq, i: f"FX|{image_id}|{sha(sq)}")
            if t:
                ev[arm] = (t, None)
        return ev

    o = (out / f"decisions_{a.perceiver}.jsonl").open("w")
    n_missing = 0

    def emit(image_id, pair, cond, base):
        nonlocal n_missing
        ev = evid(image_id, pair)
        n_missing += sum(arm not in ev for arm in arms)
        for arm, (raw, direct) in ev.items():
            stripped = strip_dx(raw, task)
            q_impl, rmass = reader(stripped)
            rec = dict(**base, perceiver=a.perceiver, arm=arm, cond=cond, image_id=image_id, pair=pkey(pair),
                       implied=q_impl, reader_mass=rmass, stripped_chars=len(stripped),
                       histology=any(t in raw.lower() for t in HISTO), **decide(pair, raw))
            if arm == "B":
                rec["direct"] = direct
            o.write(json.dumps(rec) + "\n")

    ids_here = {it["id"] for it in items}
    for pair in permutations(classes, 2):
        emit("__blank__", pair, "blank", dict(id=None, cls=None, kind="blank"))
    for it in items:
        base = dict(id=it["id"], cls=it["cls"], slide=it["slide"])
        for pair, kind in versions(it, classes):
            emit(it["id"], pair, "real", dict(**base, kind=kind))
        if it["swap_id"] in ids_here:
            d = it["swap_class"]
            for pair in ((it["cls"], d), (d, it["cls"])):
                emit(it["swap_id"], pair, "swap", dict(**base, kind="swap", swap_class=d))
    o.close()
    cpath.write_text(json.dumps(cache))
    print(f"DONE decide; missing (version, v2 arm) evidence: {n_missing}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["perceive", "decide"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", required=True, choices=list(DATA))
    ap.add_argument("--perceiver", required=True, choices=PERCEIVERS)
    ap.add_argument("--limit", type=int, help="smoke: first N images per class")
    ap.add_argument("--shard", help="k/n: this job takes items[k::n]; blank runs in shard 0")
    ap.add_argument("--subset72b", action="store_true")
    ap.add_argument("--batch", type=int, default=BATCH)
    a = ap.parse_args()
    task, mdir, arms = DATA[a.data]
    meta = json.loads((mdir / "manifest.json").read_text())
    if a.stage == "decide":
        a.shard = None
    items = select(meta["items"], a)
    out = a.out / a.data
    out.mkdir(parents=True, exist_ok=True)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| fx_sets sha256:", hashlib.sha256((ROOT / "data/splits/confirm_v2/fx_sets.json").read_bytes()).hexdigest()[:16],
          "| v3 fx_sets sha256:", hashlib.sha256(FX3_PATH.read_bytes()).hexdigest()[:16] if FX3_PATH.exists() else None,
          "| data:", a.data, task, "| images:", len(items), "| arms:", arms, flush=True)
    return {"perceive": stage_perceive, "decide": stage_decide}[a.stage](a, meta, items, out, task, mdir, arms)


if __name__ == "__main__":
    sys.exit(main())
