# Phase 2 (accuracy recovery), dev stage: pre-registration

Written 2026-11-09, **before any phase-2 candidate-2 or candidate-4 output exists**. Exploratory pre-checks that
were already seen are listed in §1; they are the reason for the expectations in §3 and §4.

## 0. Rules (user decisions 2026-11-08/09)

1. **Option pull stays 0.** No method may let the perceiver see the item's question, its options, or any item-specific
   label list. A closed-set judgement over the task's full label list was rejected (11-09). Every method below uses
   only perceiver outputs that are identical across the option pairs of an image, so pull = 0 holds by construction;
   the analysis checks this (§5).
2. **General, not dataset-picked.** One configuration per method, run on every dev dataset: D1 (UniToPatho test),
   D2 (SICAPv2 test), D3 (SICAPv2 train partition), N1 (UniToPatho train), N4 (LungHist700). Every dataset is reported.
   A dataset with B < 0.65 is uninformative (survey prereg rule); there a method can only show "no harm".
3. **Perceiver** Patho-R1-7B (the only informative perceiver), **reasoner** Qwen3-4B, DECIDE prompt and scoring as v2/v3,
   unchanged (`blind_pilot.DECIDE`, `confirm_analyse.p_truth`, unit = image × truth pair, both orderings averaged).
4. **Test** (N5, N6) is not touched here. At most 2 methods go to test (survey prereg §1).
5. The success criterion on test (non-inferiority to B) is set in the test prereg. δ = 0.05 on pooled N5 + N6,
   **confirmed by the user 2026-11-09**. Dev numbers are reported against the same δ to inform
   the choice of methods; this is not a test result.

## 1. What is already known (exploratory, seen before this prereg)

- FX-L − B: D3 −0.092, N4 −0.092, D2 −0.071, D1 −0.018, N1 +0.010 (uninformative). Findings F10, F23.
- F24: low decide mass explains ≤ 0.02 of the gap.
- F25: FX-L and A are mostly wrong on the same units. Oracle − B is D3 +0.042 and N4 +0.021, and late fusion (mean
  P(truth)) is below FX-L alone.
- F22: candidate 1 (blank-prior calibration) failed.
- F17: B's edge sits largely in the perceiver's option-aware conclusion. **Risk:** no option-free method may reach B.
  If that happens it is reported as a result.

## 2. Datasets and inputs (read-only)

| data | perceiver records (Patho-R1) | existing decisions |
|---|---|---|
| D1, D2 | FX-L: `results/v2_20261027T152026Z/d{1,2}/perceive_patho-r1-7b*.jsonl`; B, A: v1 `results/confirm_20261023T081336Z/{unitopatho,sicapv2}/perceive_patho-r1-7b*.jsonl` | `results/v2_20261027T152026Z/d{1,2}/decisions_patho-r1-7b.jsonl` |
| D3 | `results/v2_20261027T152026Z/d3/perceive_patho-r1-7b*.jsonl` | same dir |
| N1, N4 | `results/v3_20261109T003159Z/n{1,4}/perceive_patho-r1-7b.jsonl` | same dir |

The records are loaded exactly as `v3_run.stage_decide` loads them, using its source list and first-key-wins rule.

## 3. Candidate 2: FX-L + free description in one evidence (decide only)

**Arm FXA.** Evidence =

```
Description of the image:
<A output, raw, as the A arm's evidence>

Answers to fixed questions:
<FX-L evidence, exactly as the FX-L arm's: "Q: <sq>\nA: <answer_text>" lines>
```

This is passed to the DECIDE prompt unchanged.

**Secondary arm FXA-r.** The same two blocks in the reverse order: FX-L first, then the description. It is an
order-sensitivity check and is not the method.

The raw A text is used because that is what the A arm's decide step reads. B and FX-L decisions are recomputed by the
same script, and the decide cache of the existing run is preloaded, so they equal the stored ones. That equality is
asserted (§5).

**Quantities per dataset (cluster bootstrap 95% CI, clusters = manifest `slide`, 10,000 resamples, seed 20261109):**
FXA − B, FXA − FX-L, FXA − A, FXA-r − FXA.

**Pooled over the informative dev datasets** (D1, D2, D3, N4: B ≥ 0.65 in the v2/v3 analyses) as the mean of
per-dataset differences. CI: bootstrap of clusters within each dataset.

**Carry-forward rule (fixed now):** candidate 2 is carried forward only if the pooled FXA − FX-L has a lower CI bound
> 0. The dev non-inferiority reading, pooled FXA − B lower bound > −0.05, is reported. It is not required for carry
forward, because a method that beats FX-L can still be combined with candidate 4.

**Expectation, stated now (F25):** a small gain at most. The FXA − B gap is expected to stay below −0.05 on D3 and N4.

**Outcome (added 2026-11-09, after the analysis):** not carried forward. Pooled FXA − FX-L −0.023 [−0.060, +0.018].
Pooled FXA − B −0.091 [−0.131, −0.050], so not non-inferior at 0.05. Run `results/p2c2_20261109T210945Z`, full report
`docs/report_20261109_p2_candidate2.md`.

## 4. Candidate 4: K sampled FX-L perceptions, decide averaged

The design is fixed here, and the run parameters (§4.1) are fixed before its perceive jobs are submitted. Any change
to them is a deviation (§7).

- The perceiver answers each FX-L sub-question K times with sampling. This is the only change from the v2/v3 perceive
  step, which uses `do_sample=False`. All else is identical: system prompt, QUERY_BODY, SUBQ_MAX, batch.
- For each image, sample k (k = 1..K) forms one FX-L evidence from the k-th sample of every sub-question. Each
  evidence is decided as the FX-L arm is.
- The decision is P(A) averaged over the K evidences, then scored by `p_truth`.
- **Arm FX-L×K.** Secondary: agreement across the K samples, reported as a descriptive per-image stability measure
  (not used for selection, F20).

### 4.1 Run parameters (to be filled and frozen before submission)

**Frozen 2026-11-09 (user approval), before any candidate-4 perceive job was submitted.**

- K = 5, temperature = 0.7, top_p = 0.9, **top_k = 0 (off)**. Patho-R1's generation config sets no sampling
  defaults, so without top_k = 0 transformers would add its default top_k = 50.
- Seeding: the 6 FX-L sub-questions of an image go in one `generate` call with `num_return_sequences = K`, after
  `torch.manual_seed(seed_of(image_id))` (seed = 20261109 + first 8 hex digits of sha256(image_id), mod 2^31).
  So each (image, sub-question, k) sample is fixed by the image seed. This is how "seed fixed per (image,
  sub-question, k)" is implemented.
- Aggregation: FX-L×K pA = the mean over k of pA_k / (pA_k + pB_k), and pB = 1 − pA. `p_truth` then scores it
  unchanged.
- Code: `scripts/p2_c4_run.py` (perceive + decide), `scripts/p2_c4.sbatch`, `scripts/p2_c4_analyse.py`. The
  analysis was written before any output existed. A synthetic check (FX-L×K := greedy FX-L) reproduced the stored
  FX-L − B on all 5 sets and gave FX-L×K − FX-L = 0. B and greedy FX-L come from the stored decisions of the source
  runs.

### 4.2 Quantities and rule

These are the same as §3, with FX-L×K in place of FXA. Also reported: FX-L×K − FX-L, where FX-L is the greedy
FX-L run.

**Carry-forward rule:** pooled FX-L×K − FX-L lower CI bound > 0.

**Outcome (added 2026-11-10, after the analysis; N1, uninformative: FX-L×K − FX-L +0.004 [−0.058, +0.068]):** not carried
forward. Pooled FX-L×K − FX-L +0.003 [−0.028, +0.032]. Pooled FX-L×K − B −0.066 [−0.103, −0.028], so not
non-inferior at 0.05. Per set FX-L×K − FX-L: D1 −0.036, D2 −0.024, D3 +0.024, N4 +0.046 (all CIs span 0). §5
checks passed. Run `results/p2c4_20261109T211357Z`.

## 5. Checks (any failure stops the analysis and is reported)

- Recomputed B and FX-L decisions equal the stored ones: |ΔpA| < 1e-6 on every record.
- FXA, FXA-r and FX-L×K evidence is identical across all option pairs of an image (pull = 0 by construction).
- No missing A or FX-L evidence for any real image.

## 6. Limits

- One perceiver, one reasoner, the dev sets only. The dev numbers inform the selection of methods and are not claims.
- D1–D3 have been analysed many times, so selecting methods on dev is optimistic by design. This is the reason the
  test sets are held out.

## 7. Deviations

- 2026-11-09, candidate 4: no smoke run. The user chose to go straight to the full run on all 5 dev sets. Instead,
  the first images' outputs of the full run are inspected by hand: sampling actually varies across k, no
  hit_max_tokens flood, answer format is intact. If a defect is found, the run is stopped and restarted, and this
  is logged here.
- 2026-11-09, candidate 4, d1 and n1: both perceive jobs (1240235, 1240238) hit CUDA OOM on the first image, so they
  wrote no output. Cause: `num_return_sequences = K` repeats `pixel_values` K times, so the vision tower sees 6 × 5 = 30
  copies of the 1024×1024 image, and the stock Qwen2.5-VL SDPA vision attention builds one dense block-diagonal mask
  over all of their patches (a 50 GiB allocation). The greedy v3 run sent only 6 copies. Fix: the opt-in flag
  `--chunked-vision-attn` (`p2_c4_run.patch_vision_attn`) groups the cu_seqlens segments into chunks of ≤ 16384
  tokens and runs SDPA once per chunk with that chunk's own block-diagonal mask. The math is the same: a CPU float64
  check against the stock forward gave max |Δ| ≈ 2e-16. Images, prompts, seeds and the sampling parameters are
  unchanged. It is used only for d1 and n1. d2, d3 and n4 ran with stock attention. The script sha256 changes because
  of the added flag. The decide stage is unchanged.
- 2026-11-10, candidate 4, n4 hand check (§7 first-images inspection, done after the n4 job finished): 510 of 4800
  records carry `hit_max_tokens = true`. All of them sit in 17 images (all 30 samples of each). This is a counting
  artefact, not truncation. Generation pads finished rows with eos (151645), but the count excludes only the tokenizer
  pad id (151643). So when any one of an image's 30 sequences reaches SUBQ_MAX, every row of that image is flagged.
  Re-tokenising the outputs gives 16 / 4800 samples ≥ 500 tokens (one each in 16 images), i.e. real truncation 0.3%.
  Sampling varies across k for every (image, sub-question). Answer format: intact. The analysis does not use the
  field. No rerun.
