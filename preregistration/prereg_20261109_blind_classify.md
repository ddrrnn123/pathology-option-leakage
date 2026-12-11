# Prereg: phase 2, candidate 5 — blind 4-way classification, restricted to the pair; + TTA (2026-11-09)

Status: **Frozen 2026-11-09 (user approval), before any candidate-5 job was submitted.** The design, quantities, rule
and expectation below are fixed. Any change is a deviation (§7).

## 1. Question

Every question-blind arm so far reports in text and decides with a reasoner, and every one is below B. Pooled FX-L − B
is −0.068. Candidate 2 (A + FX-L) did not help. The mask control (V-1y) suggests that the text channel itself carries
little class information once verdicts are removed. This candidate drops the text channel entirely:

- **BC:** the perceiver sees the image and **all 4 task classes, never the offered pair**, and its class probabilities
  are read off directly. For an offered pair, the decision is the two classes' probabilities renormalised. No reasoner.
- **BC×T:** BC averaged over the 8 D4 views of the image (rotations and flips; histology labels do not change under
  them).
- **BD (control):** the same direct letter scoring, but the perceiver sees the offered pair. Then BC − BD is the cost
  of being question-blind when both arms use the same scoring, separate from the text-vs-direct difference.

pull = 0 for BC and BC×T by construction: the perceiver's input does not depend on the offered pair. Note that BC puts
the perceiver's own verdict into the decision on purpose. Whether such a candidate is acceptable as a method, and not
only as an upper bound for question-blind perception, is the user's call. The run answers how large that upper bound is.

## 2. Design

- **Perceiver:** Patho-R1-7B, `confirm_run.SYSTEM_PROMPT` (as in every Patho-R1 arm). One forward pass per prompt. No
  generation. P(A..D) is taken from the last-position softmax (left padding, batch 4). Letters are single tokens.
- **Prompt (BC and BD):** `"Question: <q>\nChoices:\n<lettered choices>\n\nAnswer with the letter of the correct choice
  only."`, where `q = confirm_run.question(meta)` and the choice names are `meta["names"]`.
  - BC: all 4 classes, in the 4 cyclic orders of `meta["classes"]`.
  - BD: the 2 offered choices (`confirm_run.choices`), for every version (truth + removed, both orders).
- **Views:** identity, rot90, rot180, rot270, flipLR, flipTB, transpose, transverse. BC uses the identity view; BC×T
  uses all 8. BD uses the identity view only. No stain augmentation.
- **Aggregation:**
  - p(c) = the mean over the 4 orders of P(letter of c) / P(A..D). For BC×T, average the per-view p(c) over the views.
  - Pair (x, y): pA = p(x) / (p(x) + p(y)), pB = 1 − pA.
  - BD: pA, pB = P(A), P(B). `p_truth` normalises them, and the analysis averages over both orders.
- **Blank control:** a gray (128) image of each dataset's first-image size, run through every prompt. Reported: the
  blank class distribution (BC, BC×T) and BD's A-over-B share (position bias).
- **Vision attention:** `p2_c4_run.patch_vision_attn`, the same chunked attention as candidate 4's d1 / n1 runs (exact
  math), so batches of 4 copies of a 1024² image fit.
- **Data:** D1, D2, D3 (112 each), N1, N4 (160 each); the same images as the B / FX-L runs. 40 prompts per image.
- **References:** B and FX-L are the 4B-reasoner records of `results/p2c2_20261109T210945Z`, already verified equal
  to the stored source decisions.
- **Code:** `scripts/p2_bc_run.py`, `scripts/p2_bc.sbatch` (1 × A100; Patho-R1 loaded once for all 5 sets),
  `scripts/p2_bc_analyse.py`. The analysis was written before any output existed. Synthetic checks: a perfect fake
  classifier gives BD = BC = BC×T = 1.000, and B and FX-L reproduce the stored values. Random fake probabilities give
  ≈ 0.5.
- **Smoke first:** `--limit 4` on all 5 sets (own directory). Check by hand: letter mass (median ≥ 0.5 required to go
  on), top tokens, throughput. If the mass fails, stop and report. The format would then need changing, which is a
  deviation.

- **Frozen code:** `p2_bc_run.py` sha256 `cfc5e723492a8a7d`, `p2_bc_analyse.py` `2c272ea13b2cb3e0`. Smoke job
  1241087, `results/p2bc_smoke_20261110T045930Z`.

## 3. Checks (any failure stops the analysis and is reported)

- Every image has all 32 BC and 8 BD probability records.
- BC and BC×T decisions are identical for both orders of a pair (by construction).

## 4. Quantities and rule

Accuracy, slide-cluster bootstrap (10,000, seed 20261109) and pooling over D1 D2 D3 N4 are exactly as in candidate 2.

- **Main:** BC×T − FX-L, BC×T − B.
- **Also:** BC − FX-L, BC − B, BC×T − BC (TTA effect), BC − BD (cost of blindness under direct scoring), BD − B
  (direct scoring vs text + reasoner, pair-seeing).
- **Descriptive:** 4-way top-1 accuracy of BC and BC×T; letter mass; the blank control.

**Carry-forward rule (fixed now):** pooled BC×T − FX-L lower CI bound > 0, the same form as candidates 2 and 4. Also
reported: dev non-inferiority to B, pooled BC×T − B lower bound > −0.05.

## 5. Expectation, stated now

- BC > FX-L. The perceiver's verdict was the part of B the text channel lost (V-1y).
- BC − BD small and negative, about −0.03. BD − B near 0.
- TTA small and positive, +0.01 to +0.02.
- So carry forward is likely. Non-inferiority to B is uncertain.

## 6. Limits

- One perceiver, dev sets only. D1–D3 have been analysed many times.
- BC is a classifier read-out, not evidence a reader can check. Its interpretability is lower than FX-L's.
- Letter-only prompting may sit off Patho-R1's usual reasoning format (checked by mass).
- No new labels are used. Nothing is trained or calibrated.

## 7. Deviations

1. **(2026-11-10) Answer prefill, after smoke 1241087, before any full run.** The smoke failed the format check in
   §2: median BC letter mass was 0.478 (N1) and 0.477 (N4), below 0.5 (pooled 0.625). The top token was "The" in 24%
   of BC records. Change: the assistant turn is prefilled with `Answer:`, and the letters are scored as the single
   tokens " A" to " D" (ids 362, 425, 356, 422). This applies to every arm (BC, BD, blank). Nothing else changes:
   prompt body, system prompt, views, orders, data and analysis code are the same. **The decision was made on the
   format check alone (letter mass, top token).** Smoke accuracies were seen but were not a reason for the change,
   and the carry-forward rule (§4) is unchanged. New frozen `p2_bc_run.py` sha256 `f72f73c6d44c586b`
   (`p2_bc_analyse.py` unchanged, `2c272ea13b2cb3e0`). The new smoke uses the same gate (median letter mass ≥ 0.5,
   now required on every set, not only pooled; top tokens are letters; no missing records).
