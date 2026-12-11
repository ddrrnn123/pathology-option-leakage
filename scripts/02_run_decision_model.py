"""GPU: decision-model stage; also computes the evaluator q_v(c)."""
from _gpu import dispatch, DEV

C, V2, V3 = "src/core/confirm_run.py", "src/core/v2_run.py", "src/core/v3_run.py"
TABLE = {
    ("confirmatory", "decide"): (lambda o: [[C, "decide", "--out", o, "--dataset", d, "--perceiver", p]
                                       for d in ("unitopatho", "sicapv2") for p in ("patho-r1-7b", "qwen2.5-vl-72b")],
                            "Qwen3-4B decision + evaluator, D1 D2"),
    ("fixed-subq", "decide"): (lambda o: [[V2, "decide", "--out", o, "--data", d, "--perceiver", p]
                                  for d in ("d1", "d2", "d3") for p in ("patho-r1-7b", "qwen2.5-vl-72b")], "D1-D3"),
    ("more-dev-sets", "decide"): (lambda o: [[V3, "decide", "--out", o, "--data", d, "--perceiver", "patho-r1-7b"]
                                  for d in ("n1", "n4")], "N1 N4"),
    ("second-image-model", "decide"): (lambda o: [["src/core/p3_pull_run.py", "decide", "--out", o, "--perceiver", "qwen3-vl-32b",
                                       "--data", *DEV]], "Qwen3-VL-32B evidence, main GPU env"),
    ("test", "decide4b"): (lambda o: [["src/core/p4_test_run.py", "decide4b", "--out", o]], "test, Qwen3-4B"),
    ("test", "rx"): (lambda o: [["src/core/p4_test_run.py", "rx", "--out", o]], "test, Qwen2.5-VL-72B text-only (2 GPUs)"),
    ("combined-description", "decide"): (lambda o: [["src/core/p2_c2_run.py", "--out", o, "--data", d] for d in DEV],
                         "dev decisions B / A / FX-L / FXA (candidate 2 run; reference 4B decisions)"),
    ("reasoner-72b", "decide"): (lambda o: [["src/core/p2_rx_run.py", "--out", o, "--data", *DEV]],
                         "reasoner control: Qwen2.5-VL-72B text-only (2 GPUs)"),
    ("sampled-answers", "decide"): (lambda o: [["src/core/p2_c4_run.py", "decide", "--out", o, "--data", d] for d in DEV],
                         "appendix: decisions on sampled answers"),
}
if __name__ == "__main__":
    dispatch(TABLE, __doc__)
