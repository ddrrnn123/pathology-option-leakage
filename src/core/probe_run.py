"""Perceptor leakage probe -- mode A vs mode B on the same image."""
import json, sys, hashlib, time
from pathlib import Path
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

CKPT = "WenchuanZhang/Patho-R1-7B"
import os
BASE = Path(os.environ.get("PROBE_DIR", "data/perceptor_probe"))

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

def build_body(question=None, choices=None):
    if question is None:
        prompt_body = "Please describe the pathology features in this image."
    else:
        prompt_body = (
            f"Question: {question}\n\n"
            "Answer the question and list the pathological features visible in the image that support your answer."
        )
    if choices is not None:
        prompt_body += f"\nChoices: {choices}"
    return prompt_body

def main():
    print("script sha256:", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], flush=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    print(f"items: {len(manifest)}", flush=True)

    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        CKPT, torch_dtype="auto", device_map="auto")
    model.eval()
    proc = AutoProcessor.from_pretrained(CKPT)
    print(f"model loaded in {time.time()-t0:.0f}s on {model.device}", flush=True)

    def run(img, body):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": body}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1024)
        trimmed = out[0][inputs.input_ids.shape[1]:]
        return proc.decode(trimmed, skip_special_tokens=True).strip()

    results = []
    for it in manifest:
        img = Image.open(it["image"]).convert("RGB")
        body_a = build_body()
        body_b = build_body(it["question"], it["choices"])

        print("\n" + "=" * 100, flush=True)
        print(f"ITEM {it['item']}  |  truth: {it['ground_truth']}  ({it['correct_letter']})", flush=True)
        print(f"question: {it['question']}", flush=True)
        print("=" * 100, flush=True)

        ta = time.time(); out_a = run(img, body_a); da = time.time() - ta
        print(f"\n--- MODE A  (no question)  [{da:.0f}s] ---", flush=True)
        print(f"PROMPT BODY: {body_a}", flush=True)
        print(f"OUTPUT:\n{out_a}", flush=True)

        tb = time.time(); out_b = run(img, body_b); db = time.time() - tb
        print(f"\n--- MODE B  (question + choices)  [{db:.0f}s] ---", flush=True)
        print(f"PROMPT BODY: {body_b}", flush=True)
        print(f"OUTPUT:\n{out_b}", flush=True)

        results.append({**it, "mode_a_body": body_a, "mode_b_body": body_b,
                        "mode_a_output": out_a, "mode_b_output": out_b,
                        "secs_a": da, "secs_b": db})
        (BASE / "probe_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"\n\nDONE -> {BASE/'probe_results.json'}  ({len(results)} items)", flush=True)

if __name__ == "__main__":
    sys.exit(main())
