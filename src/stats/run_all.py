"""Run one frozen analysis through capture.run and pickle its bootstrap draws."""
import pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture

R = capture.ROOT


def seed_test_pull():
    import confirm_analyse
    confirm_analyse.SEED = 20261111


JOBS = {
    "confirm": ("confirm_analyse", ["outputs/runs/confirm_20261023T081336Z"], (), None),
    "v2": ("v2_analyse", ["outputs/runs/v2_20261027T152026Z"], (), None),
    "mask": ("mask_analyse", ["outputs/runs/mask_20261028T043259Z"], (), None),
    "p2c2": ("p2_c2_analyse", ["outputs/runs/p2c2_20261109T210945Z"], (), None),
    "p2c4": ("p2_c4_analyse", ["outputs/runs/p2c4_20261109T211357Z"], (), None),
    "p2rx": ("p2_rx_analyse", ["outputs/runs/p2rx_20261110T194802Z"], (), None),
    "p2bc": ("p2_bc_analyse", ["outputs/runs/p2bc_20261111T005014Z"], (), None),
    "p3pull": ("p3_pull_analyse", ["outputs/runs/p3pull_20261111T060115Z_qwen3-vl-32b"], (), None),
    "p4test": ("p4_test_analyse", ["outputs/runs/p4test_20261117T170804Z"], (), None),
    "p4test_pullseed": ("p4_test_analyse", ["outputs/runs/p4test_20261117T170804Z"], (), seed_test_pull),
    "noleak": ("explore_noleak", [], (), None),
    "probe": ("explore_probe_analyse", [], (Path("outputs/runs/explore_probe_20261118T021403Z"),), None),
    "calrob": ("analyse", [], (R / "outputs/calibration_robustness/run_20261209T011102Z",), None),
    "cpu_checks": ("cpu_checks", [], (), None),
    "rescore": ("rescore", ["analyse", "--models", "qwen3-4b", "olmo2"], (), None),
}

if __name__ == "__main__":
    job = sys.argv[1]
    mod, argv, margs, pre = JOBS[job]
    t = time.time()
    rc, cap, reg, out = capture.run(mod, argv, margs, pre)
    import os
    o = Path(os.environ.get("SE_RAW", R / "outputs/se_pvalues/raw"))
    o.mkdir(parents=True, exist_ok=True)
    (o / f"{job}.pkl").write_bytes(pickle.dumps(dict(rc=rc, captured=cap, registry=reg, stdout=out)))
    print(job, "rc", rc, "boots", len(reg), "files", list(cap), f"{time.time() - t:.0f}s")
