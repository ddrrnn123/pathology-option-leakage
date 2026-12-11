"""Confirmatory study: option-aware agent, pair-specific sub-questions, image-description agent."""
import argparse, hashlib, json, re, sys, time
from collections import defaultdict
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
from verifier_run import SYSTEM_PROMPT
from probe_run import build_body
from blind_pilot import QUERY_WRITER, QUERY_BODY, DECIDE, tag, answer_text, parse_choice

PERCEIVERS = {"patho-r1-7b": "WenchuanZhang/Patho-R1-7B", "qwen2.5-vl-72b": "Qwen/Qwen2.5-VL-72B-Instruct"}
REASONER = "Qwen/Qwen3-4B"
SUBQ_MAX, LONG_MAX, BATCH = 512, 1024, 16

BQ_BODY = ("Question: {q}\nChoices: {c}\n\nSub-question: {sq}\n\n"
           "Answer the sub-question briefly, based only on what is visible in the image.")
READER = ("Below is a description of an H&E-stained image of a {organ} biopsy, written by an image "
          "analyst. Which of the following does the description fit best?\n\nDescription:\n{e}\n\n"
          "Options:\n{opts}\n\nAnswer with the letter only.")
DX = {"unitopatho": ["adenoma", "adenomatous", "hyperplastic", "polyp", "tubulovillous", "tubular adenoma",
                     "normal colonic mucosa", "normal mucosa"],
      "sicapv2": ["gleason", "pattern 3", "pattern 4", "pattern 5", "adenocarcinoma", "carcinoma", "cancer",
                  "malignan", "benign"]}
HISTO = ["gland", "crypt", "nucle", "epitheli", "mucosa", "stroma", "goblet", "villous", "villi", "mitos",
         "mitot", "dysplas", "atypi", "lamina propria", "mucin", "cribriform", "lumen", "basal cell"]


def load(ds):
    return json.loads((ROOT / "data/splits/confirm" / ds / "manifest.json").read_text())


def question(meta):
    return f"This is an H&E-stained image of a {meta['organ']} biopsy. What is the most likely diagnosis?"


def choices(meta, pair):
    return [f"A. {meta['names'][pair[0]]}", f"B. {meta['names'][pair[1]]}"]


def pkey(pair):
    return f"{pair[0]}|{pair[1]}"


def versions(it, classes):
    t = it["cls"]
    v = [(t, d) for d in classes if d != t] + [(d, t) for d in classes if d != t]
    a, b = it["removed_pair"]
    return [(p, "truth") for p in v] + [((a, b), "removed"), ((b, a), "removed")]


OPTION_LETTER = re.compile(r"(?<![A-Za-z0-9-])[AB](?=[.),*'\"]|[ \t]*(\n|$))|\*\*\s*\(?[AB]\b"
                           r"|\b(?i:choice|option|answer|diagnosis)\s+(?i:is\s+)?(?i:therefore\s+)?\(?[AB]\b"
                           r"|\b[AB]\s+(?:nor|or|and)\s+[AB]\b")


def strip_dx(text, ds):
    text = re.sub(r"<answer>.*?</answer>", " ", text, flags=re.S)
    text = re.sub(r"</?think>", " ", text)
    sents = re.split(r"(?<=[.!?\n])\s+", text)
    keep = [s for s in sents if not any(t in s.lower() for t in DX[ds])
            and not OPTION_LETTER.search(s)]
    return " ".join(keep).strip()


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def select(items, a):
    if a.subset72b:
        items = [i for i in items if i["subset_72b"]]
    if a.limit:
        per = defaultdict(int)
        keep = []
        for i in items:
            if per[i["cls"]] < a.limit:
                keep.append(i)
                per[i["cls"]] += 1
        items = keep
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        items = items[k::n]
    return items


def stage_queries(a, meta, items, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = out / "queries.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    for pair in permutations(meta["classes"], 2):
        k = pkey(pair)
        if k in cache:
            continue
        prompt = QUERY_WRITER.format(q=question(meta), c="\n".join(choices(meta, pair)))
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        inp = tok([text], return_tensors="pt").to(lm.device)
        with torch.no_grad():
            o = lm.generate(**inp, max_new_tokens=256, do_sample=False)
        raw = tok.decode(o[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        qs = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip() for l in raw.split("\n")]
        cache[k] = dict(raw=raw, queries=[q for q in qs if q][:6], prompt=prompt)
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        print(k, "->", cache[k]["queries"], flush=True)
    return 0


def stage_perceive(a, meta, items, out):
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    queries = json.loads((out / "queries.json").read_text())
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
        js = [(f"A|{image_id}", "A", build_body(), LONG_MAX, {})]
        for pair in pairs:
            k, c = pkey(pair), choices(meta, pair)
            js.append((f"B|{image_id}|{k}", "B", build_body(q, c), LONG_MAX, dict(pair=k)))
            for i, sq in enumerate(queries[k]["queries"]):
                js.append((f"BQ|{image_id}|{k}|{i}", "BQ", BQ_BODY.format(q=q, c=c, sq=sq), SUBQ_MAX,
                           dict(pair=k, sq_idx=i, sq=sq)))
                js.append((f"FL|{image_id}|{sha(sq)}", "FL", QUERY_BODY.format(q=sq), SUBQ_MAX, dict(sq=sq)))
        seen, uniq = set(), []
        for j in js:
            if j[0] not in seen:
                seen.add(j[0])
                uniq.append(j)
        return uniq

    if not a.shard or a.shard.startswith("0/"):
        size = Image.open(ROOT / "data/splits/confirm" / a.dataset / items[0]["image"]).size
        blank = Image.new("RGB", size, (128, 128, 128))
        run(blank, "__blank__", jobs_for("__blank__", list(permutations(meta["classes"], 2))))
        print("blank done", flush=True)
    for n, it in enumerate(items):
        img = Image.open(ROOT / "data/splits/confirm" / a.dataset / it["image"]).convert("RGB")
        run(img, it["id"], jobs_for(it["id"], [p for p, _ in versions(it, meta["classes"])]))
        print(f"{a.perceiver} {a.dataset} {n+1}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    f.close()
    print("DONE perceive", flush=True)
    return 0


def stage_decide(a, meta, items, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds = a.dataset
    queries = json.loads((out / "queries.json").read_text())
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    letters = "ABCD"
    ids = [tok.encode(L, add_special_tokens=False) for L in letters]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    cpath = out / "decide_cache.json"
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

    for pname in PERCEIVERS:
        P = {}
        for pp in sorted(out.glob(f"perceive_{pname}*.jsonl")):
            for l in pp.read_text().splitlines():
                r = json.loads(l)
                P[r["key"]] = r
        if not P:
            continue
        o = (out / f"decisions_{pname}.jsonl").open("w")

        def evid(image_id, pair):
            k = pkey(pair)
            ev = {}
            b = P.get(f"B|{image_id}|{k}")
            if b:
                ev["B"] = (b["output"], strip_dx(b["output"], ds), parse_choice(b["output"]))
            sqs = queries[k]["queries"]
            bq = [P.get(f"BQ|{image_id}|{k}|{i}") for i in range(len(sqs))]
            if all(bq):
                txt = "\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, bq))
                ev["BQ"] = (txt, strip_dx(txt, ds), None)
            fl = [P.get(f"FL|{image_id}|{sha(sq)}") for sq in sqs]
            if all(fl):
                txt = "\n".join(f"Q: {sq}\nA: {answer_text(r['output'])}" for sq, r in zip(sqs, fl))
                ev["FL"] = (txt, strip_dx(txt, ds), None)
            d = P.get(f"A|{image_id}")
            if d:
                ev["A"] = (d["output"], strip_dx(d["output"], ds), None)
            return ev

        def emit(image_id, pair, cond, base):
            for arm, (raw, stripped, direct) in evid(image_id, pair).items():
                q_impl, rmass = reader(stripped)
                rec = dict(**base, perceiver=pname, arm=arm, cond=cond, image_id=image_id, pair=pkey(pair),
                           implied=q_impl, reader_mass=rmass, stripped_chars=len(stripped),
                           histology=any(t in raw.lower() for t in HISTO), **decide(pair, raw))
                if direct is not None or arm == "B":
                    rec["direct"] = direct
                o.write(json.dumps(rec) + "\n")

        if not a.shard:
            for pair in permutations(classes, 2):
                emit("__blank__", pair, "blank", dict(id=None, cls=None, kind="blank"))
        for it in items:
            base = dict(id=it["id"], cls=it["cls"], slide=it["slide"])
            for pair, kind in versions(it, classes):
                emit(it["id"], pair, "real", dict(**base, kind=kind))
            d = it["swap_class"]
            for pair in ((it["cls"], d), (d, it["cls"])):
                emit(it["swap_id"], pair, "swap", dict(**base, kind="swap", swap_class=d))
        o.close()
        cpath.write_text(json.dumps(cache))
    print("DONE decide", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["queries", "perceive", "decide", "show"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dataset", required=True, choices=["unitopatho", "sicapv2"])
    ap.add_argument("--perceiver", choices=PERCEIVERS)
    ap.add_argument("--limit", type=int, help="smoke: first N images per class")
    ap.add_argument("--shard", help="k/n: this job takes items[k::n]; blank runs in shard 0")
    ap.add_argument("--subset72b", action="store_true")
    ap.add_argument("--batch", type=int, default=BATCH, help="perceiver batch size (72B on 1024^2 images: 4, OOM at 16)")
    a = ap.parse_args()
    meta = load(a.dataset)
    items = select(meta["items"], a)
    out = a.out / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
          "| dataset:", a.dataset, "| images:", len(items), flush=True)
    if a.stage == "show":
        it = items[0]
        pair = versions(it, meta["classes"])[0][0]
        print(build_body(question(meta), choices(meta, pair)), "\n---\n",
              BQ_BODY.format(q=question(meta), c=choices(meta, pair), sq="<sub-question>"), "\n---\n",
              READER.format(organ=meta["organ"], e="<evidence>", opts="A. ..\nB. ..\nC. ..\nD. .."))
        print([(pkey(p), k) for p, k in versions(it, meta["classes"])])
        return 0
    return {"queries": stage_queries, "perceive": stage_perceive, "decide": stage_decide}[a.stage](a, meta, items, out)


if __name__ == "__main__":
    sys.exit(main())
