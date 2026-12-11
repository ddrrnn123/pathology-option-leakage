"""Early verifier probe (not in the paper)."""
import argparse, hashlib, json, re, sys, time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "outputs/runs/perceptor_probe_20260930T041500Z"

VERIFIERS = {
    "patho-r1-7b": "WenchuanZhang/Patho-R1-7B",
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}

SYSTEM_PROMPT = (
    "A conversation between a curious user and an AI medical assistant specialized in pathology image analysis. "
    "The assistant can interpret pathology images, describe observed features, and provide possible explanations based on medical knowledge, "
    "but will never give a definitive diagnosis or prescribe treatment. "
    "The assistant must always maintain a polite, clear, and professional tone. "
    "All answers should be supported by established, reliable medical sources. "
    "The assistant should carefully consider visual details in pathology images, such as cell morphology, staining patterns, and tissue architecture. "
    "If choices are given, the answer must be given from the choices."
    "If Missing information is given, you need to focus on this part of the image."
)

CLAIM_BODY = ("Is the following statement about this image true?\n"
              "Statement: {claim}\n\n"
              "Answer with Yes or No.")
COND_PREFIX = "Proposed diagnosis: {dx}\n\n"
EC_BODY = ("Findings: {evidence}\n\n"
           "Conclusion: {dx}\n\n"
           "Looking at the image, do the findings support the conclusion? "
           "Answer with Yes or No.")


def tag(text, name):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return m.group(1).strip() if m else None


def parse_yes_no(raw):
    body = tag(raw, "answer")
    body = raw if body is None else body
    m = re.match(r"^[\s*_\"'`]*(yes|no)\b", body, re.I)
    return m.group(1).lower() if m else "invalid"


def strip_letter(choice):
    return re.sub(r"^[A-D]\.\s*", "", choice)


def build_trials():
    items = json.loads((PROBE / "probe_results.json").read_text())
    spec = json.loads((ROOT / "scripts/verifier_claims.json").read_text())
    swap = {int(k): v for k, v in spec["swap_map"].items()}
    img = lambda i: str(PROBE / f"images/item{i:02d}.png")
    by_item = {it["item"]: it for it in items}
    trials = []

    for it in items:
        i = it["item"]
        correct = it["ground_truth"]
        distractor = next(strip_letter(c) for c in it["choices"]
                          if not c.startswith(it["correct_letter"] + "."))
        evidences = {"modeA_answer": tag(it["mode_a_output"], "answer"),
                     "modeB_think": tag(it["mode_b_output"], "think")}
        for ev_name, ev in evidences.items():
            assert ev, f"item {i}: no {ev_name}"
            for dx_kind, dx in (("correct", correct), ("distractor", distractor)):
                trials.append(dict(design="ec_match", item=i, image=img(i),
                                   evidence=ev_name, dx_kind=dx_kind, dx=dx,
                                   body=EC_BODY.format(evidence=ev, dx=dx)))

    for p in spec["pairs"]:
        i = p["item"]
        for side in ("a", "b"):
            claim = p[side]["claim"]
            base = dict(item=i, side=side, exclusive=p["exclusive"], claim=claim)
            body = CLAIM_BODY.format(claim=claim)
            trials += [
                dict(base, design="claim_own", image=img(i), body=body),
                dict(base, design="claim_cond", image=img(i),
                     dx=by_item[i]["ground_truth"],
                     body=COND_PREFIX.format(dx=by_item[i]["ground_truth"]) + body),
                dict(base, design="claim_swap", image=img(swap[i]),
                     image_item=swap[i], body=body),
                dict(base, design="claim_blank", image="BLANK", body=body),
            ]
    return trials


def key(model, t):
    return hashlib.sha256(json.dumps([model, SYSTEM_PROMPT, t["body"], t["image"]]).encode()).hexdigest()[:20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--verifier", choices=VERIFIERS, action="append")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    trials = build_trials()
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], flush=True)
    print(f"trials per verifier: {len(trials)}", flush=True)
    if a.dry_run:
        for t in trials[:1] + trials[24:28]:
            print("-" * 80, f"\n[{t['design']}] item {t['item']} image {t['image']}\n{t['body']}")
        return 0

    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    a.out.mkdir(parents=True, exist_ok=True)
    blank = Image.new("RGB", (512, 512), (128, 128, 128))
    rec_path = a.out / "records.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(l)["key"] for l in rec_path.open()}

    for vname in a.verifier or list(VERIFIERS):
        t0 = time.time()
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VERIFIERS[vname], torch_dtype="auto", device_map="auto").eval()
        proc = AutoProcessor.from_pretrained(VERIFIERS[vname])
        print(f"\n=== {vname} loaded in {time.time()-t0:.0f}s", flush=True)
        for n, t in enumerate(trials):
            k = key(vname, t)
            if k in done:
                continue
            im = blank if t["image"] == "BLANK" else Image.open(t["image"]).convert("RGB")
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t["body"]}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], images=[im], return_tensors="pt").to(model.device)
            ts = time.time()
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=1024)
            raw = proc.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
            rec = dict(t, key=k, verifier=vname, checkpoint=VERIFIERS[vname],
                       raw=raw, verdict=parse_yes_no(raw), secs=round(time.time() - ts, 1))
            with rec_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{vname} {n+1}/{len(trials)} {t['design']:<11} item{t['item']} -> {rec['verdict']} ({rec['secs']}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
