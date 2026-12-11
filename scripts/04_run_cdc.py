"""GPU: calibrated direct classification and its prior probes."""
from _gpu import dispatch, DEV

TABLE = {
    ("cdc", "bc"): (lambda o: [["src/core/p2_bc_run.py", "--out", o, "--data", *DEV]],
                     "dev: BC, BCxT, BD and the grey-image prior"),
    ("test", "bc"): (lambda o: [["src/core/p4_test_run.py", "bc", "--out", o]], "test N5 N6"),
    ("cdc-probes", "bc"): (lambda o: [["src/core/explore_probe_run.py", "--out", o, "--data", *DEV]],
                      "probe sensitivity (grey 64/192, black, white, no image)"),
    ("cdc-probes-extended", "probes"): (lambda o: [["src/calibration_robustness/make_probes.py"],
                                      ["src/calibration_robustness/probe_run.py", "--out", o, "--data", *DEV]],
                           "extended probes (noise, dataset mean); make_probes is CPU"),
}
if __name__ == "__main__":
    dispatch(TABLE, __doc__)
