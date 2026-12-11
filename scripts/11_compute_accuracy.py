"""Accuracy and paired differences -> outputs/analysis/*.json, outputs/calibration_robustness/."""
from _common import run, need_outputs, has_test

need_outputs()
for mod, rdir, name in [("p2_bc_analyse", "outputs/runs/p2bc_20261111T005014Z", "p2bc.json"),
                        ("p2_rx_analyse", "outputs/runs/p2rx_20261110T194802Z", "p2rx.json"),
                        ("p2_c4_analyse", "outputs/runs/p2c4_20261109T211357Z", "p2c4.json")]:
    run(["src/stats/paper_unrounded.py", mod, rdir, name], quiet=True)
run(["src/stats/paper_unrounded_probe.py"], quiet=True)
if has_test():
    run(["src/stats/paper_unrounded.py", "p4_test_analyse", "outputs/runs/p4test_20261117T170804Z", "p4test.json"],
        quiet=True)
    run(["src/core/explore_noleak.py"], quiet=True)
run(["src/calibration_robustness/analyse.py", "outputs/calibration_robustness/run_20261209T011102Z"], quiet=True)
run(["src/calibration_robustness/cpu_checks.py"], quiet=True)
print("wrote outputs/analysis/, outputs/calibration_robustness/")
