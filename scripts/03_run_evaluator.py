"""GPU: evaluator re-scoring and the masked-evidence reader."""
from _gpu import dispatch

TABLE = {
    ("evaluator", "score"): (lambda o: [["src/evaluator_robustness/rescore.py", "score", "--model", m, "--src", o] for m in ("qwen3-4b", "olmo2")],
                             "Qwen3-4B and OLMo-2-7B re-score the agent evidence in --out (from 01 and 02)"),
    ("masked-evidence", "read"): (lambda o: [["src/core/mask_reader.py", "read", "--out", o]], "masked-evidence reader, D1-D3"),
}
if __name__ == "__main__":
    dispatch(TABLE, __doc__)
