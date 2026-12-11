"""Write the prompt templates, verbatim from the code, to configs/prompts/."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/core"))
import confirm_run as cr, probe_run as pr, blind_pilot as bp, p2_bc_run as bc

PROMPTS = {
    "perceiver_system_prompt.txt": cr.SYSTEM_PROMPT,
    "option_aware_agent.txt": pr.build_body("{question}", "{choices}"),
    "image_description_agent.txt": pr.build_body(),
    "subquestion_writer.txt": bp.QUERY_WRITER,
    "subquestion_perceiver.txt": bp.QUERY_BODY,
    "bq_subquestion.txt": cr.BQ_BODY,
    "direct_classification.txt": bc.BODY,
    "direct_classification_prefill.txt": bc.PREFILL,
    "decision_model.txt": bp.DECIDE,
    "evaluator.txt": cr.READER,
}

if __name__ == "__main__":
    out = ROOT / "configs/prompts"; out.mkdir(parents=True, exist_ok=True)
    for name, text in PROMPTS.items():
        (out / name).write_text(text)
        print(f"wrote configs/prompts/{name} ({len(text)} chars)")
