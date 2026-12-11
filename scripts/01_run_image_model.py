"""GPU: image-model (perceiver) stage, and the sub-question writer."""
from _gpu import dispatch, DEV

C, V2, V3 = "src/core/confirm_run.py", "src/core/v2_run.py", "src/core/v3_run.py"
TABLE = {
    ("confirmatory", "queries"): (lambda o: [[C, "queries", "--out", o, "--dataset", d] for d in ("unitopatho", "sicapv2")],
                             "FL sub-questions per ordered pair (Qwen3-4B), D1 D2"),
    ("confirmatory", "perceive"): (lambda o: [[C, "perceive", "--out", o, "--dataset", d, "--perceiver", p]
                                         for d in ("unitopatho", "sicapv2") for p in ("patho-r1-7b", "qwen2.5-vl-72b")],
                              "arms B, BQ, FL, A on D1 D2 (confirmatory)"),
    ("fixed-subq", "perceive"): (lambda o: [[V2, "perceive", "--out", o, "--data", d, "--perceiver", p]
                                    for d in ("d1", "d2", "d3") for p in ("patho-r1-7b", "qwen2.5-vl-72b")],
                         "FX-L, FX-G on D1 D2; all arms on D3"),
    ("more-dev-sets", "perceive"): (lambda o: [[V3, "perceive", "--out", o, "--data", d, "--perceiver", "patho-r1-7b"]
                                    for d in ("n1", "n4")], "arms B, A, FX-L on N1 N4"),
    ("second-image-model", "perceive"): (lambda o: [["src/core/p3_pull_run.py", "perceive", "--out", o, "--perceiver",
                                         "qwen3-vl-32b", "--data", *DEV]], "arm B with Qwen3-VL-32B (Qwen3-VL env)"),
    ("test", "perceive"): (lambda o: [["src/core/p4_test_run.py", "perceive", "--out", o]],
                             "held-out test N5 N6: arms B, A, FX-L"),
    ("sampled-answers", "perceive"): (lambda o: [["src/core/p2_c4_run.py", "perceive", "--out", o, "--data", d] for d in DEV],
                           "appendix: K=5 sampled FX-L answers"),
}
if __name__ == "__main__":
    dispatch(TABLE, __doc__)
