"""Write the two fixed sub-question sets per task (prereg_20261027_fixed_subq §3)."""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_run import DX, OPTION_LETTER, REASONER, ROOT, load, question
from blind_pilot import QUERY_WRITER

out = ROOT / "data/splits/confirm_v2/fx_sets.json"
if out.exists():
    sys.exit(f"{out} exists; frozen sets are not regenerated")

doc = (ROOT / "docs/fixed_subq_guideline.md").read_text()


def guideline(header):
    sec = doc.split(header)[1].split("\n## ")[0]
    return [row.split("|")[2].strip() for row in sec.splitlines() if re.match(r"\|\s*\d\s*\|", row)]


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(REASONER)
lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()

sets = {}
for ds, header in (("unitopatho", "## D1"), ("sicapv2", "## D2")):
    meta = load(ds)
    c = [f"{'ABCD'[i]}. {meta['names'][k]}" for i, k in enumerate(meta["classes"])]
    prompt = QUERY_WRITER.format(q=question(meta), c="\n".join(c))
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inp = tok([text], return_tensors="pt").to(lm.device)
    with torch.no_grad():
        o = lm.generate(**inp, max_new_tokens=256, do_sample=False)
    raw = tok.decode(o[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
    qs = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip() for l in raw.split("\n")]
    fxl = [q for q in qs if q][:6]
    fxg = guideline(header)
    assert len(fxg) == 6, (ds, fxg)
    check = {arm: [dict(q=q, dx=[w for w in DX[ds] if w in q.lower()], letter=bool(OPTION_LETTER.search(q)))
                   for q in qs_] for arm, qs_ in (("FX-L", fxl), ("FX-G", fxg))}
    sets[ds] = {"FX-L": dict(queries=fxl, raw=raw, prompt=prompt), "FX-G": dict(queries=fxg), "check": check}
    print(f"== {ds}")
    for arm in ("FX-L", "FX-G"):
        for r in check[arm]:
            print(f"  {arm}  {'DX ' + str(r['dx']) if r['dx'] else 'ok':12s}{'LETTER ' if r['letter'] else ''}{r['q']}")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(sets, indent=1, ensure_ascii=False))
print("wrote", out)
