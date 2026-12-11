"""Option pull of the option-aware agent -> outputs/analysis/p3pull.json."""
from _common import ROOT, run, need_outputs, has_test

need_outputs()
run(["src/stats/paper_unrounded.py", "p3_pull_analyse", "outputs/runs/p3pull_20261111T060115Z_qwen3-vl-32b", "p3pull.json"])
if has_test() and any((ROOT / "outputs/evaluator_robustness").glob("prompt_probs_*.jsonl")):
    run(["src/evaluator_robustness/rescore.py", "analyse", "--models", "qwen3-4b", "olmo2"], quiet=True)
print("wrote outputs/analysis/p3pull.json")
