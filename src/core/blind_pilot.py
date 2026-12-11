"""Hypothesis-blind perception pilot."""
import argparse, hashlib, json, re, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/splits/unitopatho_pilot"
sys.path.insert(0, str(ROOT / "src/core"))
from verifier_run import SYSTEM_PROMPT
from probe_run import build_body

PERCEIVERS = {"patho-r1-7b": "WenchuanZhang/Patho-R1-7B", "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct"}
REASONER = "Qwen/Qwen3-4B"

QUERY_WRITER = (
    "You must decide between the choices below for a pathology image that you cannot see. "
    "An image analyst can see the image but will NOT be told the question or the choices. "
    "Write up to 6 short questions to ask the analyst about visible histological features "
    "that would help you decide. Do not mention any of the choices or any diagnosis by name.\n\n"
    "Question: {q}\nChoices:\n{c}\n\n"
    "Output one question per line, nothing else.")
QUERY_BODY = "Question: {q}\n\nAnswer briefly, based only on what is visible in the image."

PROTOCOL = [
    ("Crypt / gland architecture:", ["straight, evenly spaced test-tube crypts",
                                      "crypts with serrated (saw-tooth) luminal outline",
                                      "crowded, branching tubular glands",
                                      "finger-like villous projections", "not assessable"]),
    ("Epithelial nuclei:", ["small, round, basally located",
                            "elongated, pencil-shaped, crowded or pseudostratified", "not assessable"]),
    ("Goblet cells / mucin:", ["abundant, normally distributed", "reduced or depleted", "not assessable"]),
    ("Extent of villous architecture in the lesion:", ["none", "less than a quarter",
                                                       "a quarter or more", "not assessable"]),
    ("Surface maturation (nuclei becoming smaller towards the surface):",
     ["present", "absent, atypia reaches the surface", "not assessable"]),
    ("Overall tissue:", ["colonic mucosa", "not colonic mucosa / not assessable"]),
]


def protocol_body(i):
    q, opts = PROTOCOL[i]
    return q + "\nOptions:\n" + "\n".join(f"({chr(97 + k)}) {o}" for k, o in enumerate(opts)) + \
        "\nAnswer with one letter."


DECIDE = ("You are given a question about a pathology image, which you cannot see, and evidence "
          "about the image from an image analyst.\n\nQuestion: {q}\nChoices:\n{c}\n\n"
          "Evidence:\n{e}\n\nAnswer with the letter of the correct choice only.")
READBACK = ("Someone had to decide between the choices below for a pathology image. They chose to "
            "ask an image analyst the following questions (the answers are not shown).\n\n"
            "Question: {q}\nChoices:\n{c}\n\nQuestions asked:\n{e}\n\n"
            "Which choice did they most likely suspect? Answer with the letter only.")

DX_TERMS = ["adenoma", "adenomatous", "hyperplastic", "polyp", "tubulovillous", "tubular adenoma",
            "normal colonic mucosa", "normal mucosa"]
HISTO_TERMS = ["gland", "crypt", "nucle", "epitheli", "mucosa", "stroma", "goblet", "villous", "villi",
               "mitos", "mitot", "dysplas", "atypi", "lamina propria", "mucin"]


def tag(text, name):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return m.group(1).strip() if m else None


def answer_text(out):
    a = tag(out, "answer")
    if a is not None:
        return a
    return out.split("</think>")[-1].strip()


def parse_letter(text, n):
    t = text.strip().lower()
    letters = "abcdefgh"[:n]
    m = re.fullmatch(rf"\(?([{letters}])\)?[.:]?(\s.*)?", t, re.S)
    if m:
        return m.group(1)
    found = set(re.findall(rf"\(([{letters}])\)", t))
    return found.pop() if len(found) == 1 else None


def parse_choice(text):
    a = tag(text, "answer")
    if a is not None:
        m = re.fullmatch(r"\s*\(?([AB])\)?(\.|:|\s.*)?", a, re.S)
        return m.group(1) if m else None
    m = re.search(r"\*\*\s*([AB])[.)]\s", text)
    return m.group(1) if m else None


EXTRACT = ("Below is a multiple-choice question and the reply of an image analyst. Which option "
           "does the reply select? Report only what the reply states; do not judge whether it is "
           "right. If the reply does not clearly select exactly one option, answer none.\n\n"
           "{q}\n\nReply:\n{r}\n\nAnswer with the option letter only, or none.")
EXPLICIT = re.compile(r"(?:correct|final|best)\s+(?:answer|choice|option)\s+(?:is|would be)\s*:?\s*"
                      r"(?:\*\*)?\(?(?:option\s+)?([a-h])\)", re.I)


def strip_dx(text):
    text = re.sub(r"<answer>.*?</answer>", " ", text, flags=re.S)
    text = re.sub(r"</?think>", " ", text)
    sents = re.split(r"(?<=[.!?\n])\s+", text)
    keep = [s for s in sents if not any(t in s.lower() for t in DX_TERMS)
            and not re.search(r"\b(choice|option)\s*[AB]\b|\b[AB]\.\s", s)]
    return " ".join(keep).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def choices_key(it):
    return " | ".join(it["choices"])


def stage_queries(a, items):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = a.out / "queries.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    for it in items:
        k = choices_key(it)
        if k in cache:
            continue
        prompt = QUERY_WRITER.format(q=it["question"], c="\n".join(it["choices"]))
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        inp = tok([text], return_tensors="pt").to(lm.device)
        with torch.no_grad():
            out = lm.generate(**inp, max_new_tokens=256, do_sample=False)
        raw = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        qs = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip() for l in raw.split("\n")]
        qs = [q for q in qs if q][:6]
        cache[k] = dict(raw=raw, queries=qs, prompt=prompt)
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        print(k, "->", qs, flush=True)
    return 0


def stage_perceive(a, items):
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    queries = json.loads((a.out / "queries.json").read_text())
    ckpt = PERCEIVERS[a.perceiver]
    rec_path = a.out / f"perceive_{a.perceiver}.jsonl"
    done = set()
    if rec_path.exists():
        for l in rec_path.read_text().splitlines():
            r = json.loads(l)
            done.add(r["key"])
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype="auto", device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(ckpt)
    proc.tokenizer.padding_side = "left"
    print(f"{a.perceiver} loaded in {time.time()-t0:.0f}s", flush=True)

    def gen(img, bodies, max_new):
        texts = [proc.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": b}]}],
            tokenize=False, add_generation_prompt=True) for b in bodies]
        inp = proc(text=texts, images=[img] * len(texts), padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        gen_ids = out[:, inp.input_ids.shape[1]:]
        outs = [proc.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
        hit = [int((g != proc.tokenizer.pad_token_id).sum()) >= max_new for g in gen_ids]
        return outs, hit

    f = rec_path.open("a")

    def run(key, img, arm, bodies, max_new, **meta):
        if key in done:
            return
        t = time.time()
        outs, hit = gen(img, bodies, max_new)
        for qi, (b, o, h) in enumerate(zip(bodies, outs, hit)):
            f.write(json.dumps(dict(key=key, perceiver=a.perceiver, checkpoint=ckpt, arm=arm, query_idx=qi,
                                    body=b, output=o, hit_max_tokens=h,
                                    secs=round((time.time() - t) / len(bodies), 2), **meta),
                               ensure_ascii=False) + "\n")
        f.flush()
        done.add(key)

    blank = Image.new("RGB", (1024, 1024), (128, 128, 128))
    imgs = {it["id"]: it["image"] for it in items}
    proto_bodies = [protocol_body(i) for i in range(len(PROTOCOL))]

    for iid, rel in [("__blank__", None)] + sorted(imgs.items()):
        img = blank if rel is None else Image.open(DATA / rel).convert("RGB")
        run(f"A|{iid}", img, "A", [build_body()], 1024, image_id=iid)
        run(f"FP|{iid}", img, "FP", proto_bodies, 384, image_id=iid)
    print("A / FP done", flush=True)

    for n, it in enumerate(items):
        k = choices_key(it)
        qs = queries[k]["queries"]
        b_body = build_body(it["question"], it["choices"])
        q_bodies = [QUERY_BODY.format(q=q) for q in qs]
        for cond, img in (("blank", blank), ("real", Image.open(DATA / it["image"]).convert("RGB")),
                          ("swap", Image.open(DATA / it["swap_image"]).convert("RGB"))):
            scope = k if cond == "blank" else it["id"]
            run(f"B|{cond}|{scope}", img, "B", [b_body], 1024, cond=cond, scope=scope,
                image_id="__blank__" if cond == "blank" else (it["id"] if cond == "real" else it["swap_id"]))
            run(f"FL|{cond}|{scope}", img, "FL", q_bodies, 384, cond=cond, scope=scope,
                image_id="__blank__" if cond == "blank" else (it["id"] if cond == "real" else it["swap_id"]))
        if n % 10 == 0:
            print(f"{a.perceiver} items {n+1}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    f.close()
    print("DONE perceive", flush=True)
    return 0


def evidence_blocks(it, P, queries, cond, FPL):
    scope = choices_key(it) if cond == "blank" else it["id"]
    img_id = {"blank": "__blank__", "real": it["id"], "swap": it["swap_id"]}[cond]
    ev = {}
    b = P.get(f"B|{cond}|{scope}")
    if b:
        ev["B_raw"] = b[0]["output"]
        ev["B_strip"] = strip_dx(b[0]["output"])
    d = P.get(f"A|{img_id}")
    if d:
        ev["A"] = d[0]["output"]
        ev["A_strip"] = strip_dx(d[0]["output"])
    fl = P.get(f"FL|{cond}|{scope}")
    if fl:
        qs = queries[choices_key(it)]["queries"]
        ev["FL"] = "\n".join(f"Q: {q}\nA: {answer_text(r['output'])}" for q, r in zip(qs, fl))
    L = FPL.get(img_id)
    if L:
        ev["FP"] = "\n".join(f"{PROTOCOL[i][0]} {PROTOCOL[i][1][ord(l) - 97] if l else 'no valid answer'}"
                             for i, l in enumerate(L))
    return ev


def protocol_rule(L, options):
    q1, q2, q4, q5 = L[0], L[1], L[3], L[4]
    dysplasia = q2 == "b" or q5 == "b"
    villous = q1 == "d" or q4 == "c"
    serrated = q1 == "b"
    cls = ("TVA" if villous else "TA") if dysplasia else ("HP" if serrated else ("NORM" if q1 == "a" else None))
    if cls in options:
        return "AB"[options.index(cls)], cls, L
    return None, cls, L


def stage_decide(a, items):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    queries = json.loads((a.out / "queries.json").read_text())
    tok = AutoTokenizer.from_pretrained(REASONER)
    lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()
    ids = {L: tok.encode(L, add_special_tokens=False) for L in "AB"}
    assert all(len(v) == 1 for v in ids.values()), ids
    cache_path = a.out / "decide_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def pick(prompt):
        h = hashlib.sha256(prompt.encode()).hexdigest()
        if h not in cache:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                p = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            pa, pb = p[ids["A"][0]].item(), p[ids["B"][0]].item()
            top = tok.decode([int(p.argmax())])
            cache[h] = dict(pA=pa, pB=pb, mass=pa + pb, top=top)
        return cache[h]

    ex_path = a.out / "fp_extract.jsonl"
    ex_out = ex_path.open("w")

    def extract(rec):
        i = rec["query_idx"]
        n = len(PROTOCOL[i][1])
        txt = answer_text(rec["output"])
        lone = parse_letter(txt, n)
        exp = {m.lower() for m in EXPLICIT.findall(rec["output"])} & set("abcdefgh"[:n])
        if lone:
            letter, how = lone, "lone_letter"
        elif len(exp) == 1:
            letter, how = exp.pop(), "explicit"
        else:
            prompt = EXTRACT.format(q=protocol_body(i), r=rec["output"])
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inp = tok([text], return_tensors="pt").to(lm.device)
            with torch.no_grad():
                o = lm.generate(**inp, max_new_tokens=8, do_sample=False)
            raw = tok.decode(o[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip().lower()
            m = re.fullmatch(r"\(?([a-h])\)?\.?", raw)
            letter = m.group(1) if m and m.group(1) in "abcdefgh"[:n] else None
            how = f"extractor:{raw}"
        ex_out.write(json.dumps(dict(perceiver=rec["perceiver"], image_id=rec["image_id"], query_idx=i,
                                     letter=letter, how=how)) + "\n")
        return letter

    FPLS = {}
    for pname in PERCEIVERS:
        pp = a.out / f"perceive_{pname}.jsonl"
        if pp.exists():
            fps = defaultdict(list)
            for l in pp.read_text().splitlines():
                rec = json.loads(l)
                if rec["arm"] == "FP":
                    fps[rec["image_id"]].append(rec)
            FPLS[pname] = {iid: [extract(r) for r in sorted(rs, key=lambda x: x["query_idx"])]
                           for iid, rs in fps.items()}
    ex_out.close()

    out = (a.out / "decisions.jsonl").open("w")
    for it in items:
        c = "\n".join(it["choices"])
        base = dict(id=it["id"], cls=it["cls"], distractor=it["distractor"], truth=it["truth_letter"],
                    swap_truth=it["swap_truth_letter"])
        r = pick(DECIDE.format(q=it["question"], c=c, e="(none)"))
        out.write(json.dumps(dict(**base, perceiver=None, arm="T", cond=None, **r)) + "\n")
        r = pick(READBACK.format(q=it["question"], c=c, e="\n".join(queries[choices_key(it)]["queries"])))
        out.write(json.dumps(dict(**base, perceiver=None, arm="readback", cond=None, **r)) + "\n")
        for pname in PERCEIVERS:
            pp = a.out / f"perceive_{pname}.jsonl"
            if not pp.exists():
                continue
            P = {}
            for l in pp.read_text().splitlines():
                rec = json.loads(l)
                P.setdefault(rec["key"], []).append(rec)
            for k in P:
                P[k].sort(key=lambda x: x["query_idx"])
            for cond in ("real", "blank", "swap"):
                for arm, e in evidence_blocks(it, P, queries, cond, FPLS[pname]).items():
                    r = pick(DECIDE.format(q=it["question"], c=c, e=e or "(empty)"))
                    out.write(json.dumps(dict(**base, perceiver=pname, arm=arm, cond=cond,
                                              evidence_chars=len(e), **r)) + "\n")
                scope = choices_key(it) if cond == "blank" else it["id"]
                b = P.get(f"B|{cond}|{scope}")
                if b:
                    out.write(json.dumps(dict(**base, perceiver=pname, arm="B_direct", cond=cond,
                                              letter=parse_choice(b[0]["output"]))) + "\n")
                img_id = {"blank": "__blank__", "real": it["id"], "swap": it["swap_id"]}[cond]
                if img_id in FPLS[pname]:
                    letter, cls, L = protocol_rule(FPLS[pname][img_id], it["options"])
                    out.write(json.dumps(dict(**base, perceiver=pname, arm="FP_rule", cond=cond,
                                              letter=letter, rule_class=cls, answers=L)) + "\n")
        cache_path.write_text(json.dumps(cache))
    out.close()
    print("DONE decide", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["queries", "perceive", "decide", "show"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--perceiver", choices=PERCEIVERS)
    ap.add_argument("--limit", type=int, help="smoke run: first N items")
    a = ap.parse_args()
    items = json.loads((DATA / "manifest.json").read_text())
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    print("script sha256:", sha(__file__), "| manifest sha256:", sha(DATA / "manifest.json"),
          "| items:", len(items), flush=True)
    if a.stage == "show":
        it = items[0]
        print(build_body(it["question"], it["choices"]), "\n---\n", build_body(), "\n---\n",
              protocol_body(0), "\n---\n", QUERY_WRITER.format(q=it["question"], c="\n".join(it["choices"])))
        return 0
    return {"queries": stage_queries, "perceive": stage_perceive, "decide": stage_decide}[a.stage](a, items)


if __name__ == "__main__":
    sys.exit(main())
