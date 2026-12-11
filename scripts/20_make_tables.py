"""Write the paper tables from outputs/ into tables/."""
import shutil
from _common import ROOT, run

T = ROOT / "tables"
T.mkdir(exist_ok=True)
for s in ["paper_table1", "paper_table2", "paper_table_test", "paper_table_noleak", "paper_table_probe", "paper_appendix_E"]:
    run([f"src/core/{s}.py"], quiet=True)
shutil.copy(ROOT / "outputs/calibration_robustness/table_probe_extended.tex", T)
shutil.copy(ROOT / "outputs/evaluator_robustness/table_evaluator_robustness.tex", T)
print("wrote", ", ".join(sorted(p.name for p in T.iterdir())))
