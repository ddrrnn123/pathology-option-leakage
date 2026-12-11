"""Write one FX-L sub-question set per test set (prereg_20261111_test_n5n6 §3)."""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_tasks import DX_V4 as DX_V3, TASKS, V4 as V3
from confirm_run import OPTION_LETTER, REASONER, question
from blind_pilot import QUERY_WRITER

out = V3 / "fx_sets.json"
if out.exists():
    sys.exit(f"{out} exists; sets are not regenerated")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(REASONER)
lm = AutoModelForCausalLM.from_pretrained(REASONER, torch_dtype="auto", device_map="auto").eval()

sets = {}
for ds, (task, mdir, _) in TASKS.items():
    meta = json.loads((mdir / "manifest.json").read_text())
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
    check = [dict(q=q, dx=[w for w in DX_V3[task] if w in q.lower()], letter=bool(OPTION_LETTER.search(q)))
             for q in fxl]
    sets[task] = {"FX-L": dict(queries=fxl, raw=raw, prompt=prompt), "check": check}
    print(f"== {ds}")
    for r in check:
        print(f"  {'DX ' + str(r['dx']) if r['dx'] else 'ok':16s}{'LETTER ' if r['letter'] else ''}{r['q']}")
out.write_text(json.dumps(sets, indent=1, ensure_ascii=False))
print("wrote", out)
