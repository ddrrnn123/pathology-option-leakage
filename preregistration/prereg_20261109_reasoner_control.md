# Prereg: reasoner control — is the FX-L − B gap a reasoner limit? (2026-11-09)

Status: **Frozen 2026-11-09 (user approval), before any reasoner-control job was submitted.** The design, quantities,
rule and expectation below are fixed. Any change is a deviation (§7).

## 1. Question

With question-blind FX-L evidence, Patho-R1 → Qwen3-4B is below B. Pooled over D1 D2 D3 N4,
FX-L − B = −0.068 [−0.107, −0.032] (`p2_c2_analyse`). Does a much stronger reasoner close this gap?

- **If it does**, the information is in the FX-L evidence and the 4B reasoner fails to use it. The reasoner is the
  bottleneck.
- **If it does not**, the gap is more likely in the evidence itself (perception). This is a weaker reading: every
  reasoner might fail the same way.

This is a control, not a phase-2 candidate. It is not a method for raising accuracy, and it is not taken to the test
sets on its own.

## 2. Design (decide only)

- **Reasoner:** Qwen/Qwen2.5-VL-72B-Instruct (local snapshot, bf16), used text-only. It gets no image and no image
  tokens. It replaces Qwen3-4B, and nothing else changes.
  - Why this model: it is the only reasoner much stronger than 4B that is cached locally (no download). Its language
    model is Qwen2.5-72B.
  - Known confounds: it is a different family and generation from Qwen3-4B. It is VL-tuned, and it has more pathology
    prior knowledge. "Stronger reasoner" here means all of these together.
- **Chat template:** the 72B tokenizer's own. It adds Qwen2.5's default system line, "You are a helpful assistant."
  Qwen3-4B was run with `enable_thinking=False`. The 72B has no thinking mode.
- **Scoring:** one forward pass per prompt. P(A..D) is taken from the last-position softmax, as
  `v3_run.stage_decide.probs`. The letters A–D are single tokens (checked: ids 32–35).
- **Unchanged from the 4B runs:** perceiver records (`p2_c2_run.SRC`, loaded as `v3_run.stage_decide`, first key wins),
  DECIDE prompt, choices, versions (real images; truth + removed kinds), evidence strings.
- **Arms:** B, A, FX-L.
- **Data:** D1, D2, D3 (112 images each), N1, N4 (160 each). About 15.7k prompts.
- **4B reference:** the candidate-2 run `results/p2c2_20261109T210945Z` (B / A / FX-L records). They were already
  verified equal to the stored source decisions (0 mismatches).
- **Code:** `scripts/p2_rx_run.py`, `scripts/p2_rx.sbatch` (2 × A100 80 GB, 200 GB RAM; 72B loaded once for all 5
  sets), `scripts/p2_rx_analyse.py`. The analysis was written before any output existed. A synthetic check fed the 4B
  records in as if they were 72B output. It gave dGap = 0 on all sets and reproduced the stored FX-L − B (D3 −0.092,
  N4 −0.092, pooled −0.068).
- **Smoke first:** `--limit 8` on all 5 sets. Then check the throughput, the A+B probability mass and the top tokens
  by hand, and only then submit the full run. The smoke output goes to its own directory.

- **Frozen code:** `p2_rx_run.py` sha256 `5ccbd2493fbff78b`, `p2_rx_analyse.py` `a1fd426ff38a6449`. Smoke job 1240937,
  `results/p2rx_smoke_20261110T033711Z`.

## 3. Checks (any failure stops the analysis and is reported)

- Every 72B record has a 4B record with the same (id, arm, pair, kind) and the same evidence sha256, and vice versa.
  Only the reasoner differs.
- No missing evidence.

## 4. Quantities and rule

Per dataset and pooled over the informative sets (D1 D2 D3 N4, the same set as candidate 2). Slide-cluster bootstrap
95% CI, 10,000 resamples, seed 20261109. Pooled = mean of per-dataset values, with clusters resampled within each
dataset.

- **Main:** dGap = (FX-L − B)_72B − (FX-L − B)_4B, computed per image, then bootstrapped. Positive means the gap
  shrinks.
- **Also reported:** accuracy per arm under both reasoners; 72B − 4B per arm (B, A, FX-L); (FX-L − B)_72B; the same
  dGap for A; the share of 72B records with A+B mass < 0.5.

**Reading rule (fixed now):**

- **Reasoner explains part of the gap:** pooled dGap lower CI bound > 0.
- **Reasoner is not the main bottleneck:** pooled dGap upper CI bound < half the 4B gap (0.068 / 2 = 0.034). That is,
  even the optimistic end closes less than half of the gap.
- Both can hold at once (it explains a small part). If neither holds, the result is inconclusive.
- Also reported: the share of the gap closed, as the point estimate dGap / 0.068.

## 5. Expectation, stated now

The gap does not close much. Pooled dGap is expected near 0, with the upper bound < 0.034, so "not the main
bottleneck".

Reason: in the strip and mask controls (V-1x, V-1y), much of B's edge comes from the perceiver's own stated verdict,
and B's perceiver sees the options. FX-L has no such verdict, and a reasoner cannot recover it. The 72B may raise B as
well as FX-L. A is expected to gain more than FX-L, because A's free text is longer and harder to read.

## 6. Limits

- One perceiver, one alternative reasoner (with the confounds in §2), dev sets only. D1–D3 have been analysed many
  times.
- A null result does not show that the evidence lacks the information. It shows only that this stronger reasoner does
  not extract it.
- Decision accuracy only. No blank or swap conditions.

## 7. Deviations

(none yet)
