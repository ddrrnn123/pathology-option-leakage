# Prereg: does mode B's option pull survive stronger perceivers? (2026-11-11)

Status: **Frozen 2026-11-11 (user approval, thresholds as proposed), before any job was submitted.** The design,
quantities, rules and expectation below are fixed. Any change is a deviation (§8).

## 1. Question

The case for question-blind perception rests on option pull. When the perceiver sees the offered pair (mode B), its
description of a fixed image drifts toward the offered options. With Patho-R1-7B as perceiver, B's pull is > 0 on
every dev set (recomputed with `p3_pull_analyse.py` from the stored records):

| set | B acc | B pull [95% CI] | blank pull |
|---|---|---|---|
| D1 | 0.673 | 0.094 [0.058, 0.126] | 0.194 |
| D2 | 0.738 | 0.037 [0.019, 0.057] | −0.008 |
| D3 | 0.735 | 0.059 [0.038, 0.082] | 0.043 |
| N4 | 0.821 | 0.035 [0.017, 0.052] | −0.037 |
| pooled D1 D2 D3 N4 | 0.742 | **0.056 [0.044, 0.068]** | — |
| N1 (uninformative) | 0.556 | 0.090 [0.064, 0.114] | 0.109 |

The reasoner control (`docs/prereg_20261109_reasoner_control.md`) found that a stronger reasoner closes the
FX-L − B gap. That leads to the opposite question for the perceiver: **is option pull a weakness of a small 7B
perceiver that goes away with a stronger, more recent one?** If so, question-blind perception loses most of its
motivation. If pull persists in a perceiver at least as accurate as Patho-R1, it is not just a small-model artefact.

Prior data: Qwen2.5-VL-72B as perceiver (v2 records) also had pull > 0 (D1 0.126, D2 0.018, D3 0.032), but its
B accuracy (0.57–0.61) was far below Patho-R1. It is weaker at pathology, not stronger, so it does not answer the
question.

## 2. Design

- **Perceivers (new):**
  - `lingshu-medical-mllm/Lingshu-32B` (medical generalist; Qwen2.5-VL architecture; 2025-06). Lingshu-7B scores
    level with Patho-R1-7B on public pathology VQA (PathBind avg 64.1 vs 63.6, arXiv 2607.21065).
  - `Qwen/Qwen3-VL-32B-Instruct` (recent general VLM; 2025-10; snapshot `0cfaf481`). PathMMU-tiny 62.6 vs Patho-R1
    63.1 in the same paper, with less no-image accuracy (41.9 vs 47.8).
  - No open model clearly above Patho-R1-7B on patch-level pathology VQA was found (search 2026-11-10). That is why
    §5 tests "at least as strong" on our own data, not assumed.
- **Reference:** Patho-R1-7B B records already stored (`p2_c2_run.SRC`: v2 D1–D3, where D1/D2 B are v1 records
  re-scored by v2's decide; v3 N1/N4). These are the same records every phase-2 comparison used. They are not rerun.
- **Arm:** B only, i.e. PathAgent mode-B body with the question and the offered pair, `confirm_run.SYSTEM_PROMPT`,
  greedy, `max_new_tokens` 1024 (LONG_MAX), batch 16. These are exactly the Patho-R1 settings. All 8 real versions
  per image (6 truth-containing + the removed pair, both orders), plus the blank control (gray 128 image, all 12
  ordered pairs).
- **Data:** D1, D2, D3 (112 images each), N1, N4 (160 each), the same images as the reference.
- **Decide:** Qwen3-4B, `v3_run.stage_decide` unchanged: the DECIDE prompt for accuracy, and the READER on the
  stripped text (§10.5 strip, the same DX lexicons) for the implied q(c). This is the same code and the same reasoner
  as the reference.
- **Code:** `scripts/p3_pull_run.py` is a thin wrapper that calls `v3_run.stage_perceive` / `stage_decide`
  unchanged. It does three things: registers the two perceivers, sets arms = ["B"], and for Qwen3-VL replaces the
  class loader (the log prints the loaded class). `scripts/p3_pull.sbatch` runs on 2 × A100: perceive, then decide,
  on all 5 sets. Qwen3-VL perceive runs in `.venv-qwen3vl` (torch 2.6.0, transformers 4.57.1). Lingshu perceive and
  all decides run in `.venv-local` (transformers 4.51), as the reference did.
- **Image input:** each model uses its own default processor. For a 1024² image: Lingshu / Patho-R1 74×74 patches
  (1369 visual tokens), Qwen3-VL 64×64 (1024 tokens). Neither model downsamples much below native resolution.
- **Analysis:** `scripts/p3_pull_analyse.py`, written before any output existed. Synthetic checks: Patho-R1's own
  records relabelled as a new perceiver reproduce the reference exactly (Δacc = Δpull = 0, reading "pull persists").
  The same records with uniform q(c) give pull = 0 (reading "pull small").
- **Smoke first:** `--limit 2` (first 2 images per class) on all 5 sets, own directory, for each perceiver. Checked
  by hand, for defects only: the loaded class, non-empty outputs, hit-max-tokens share, decide/reader mass,
  throughput and memory. No accuracy or pull is read from the smoke.
- **Frozen code (at approval):** `p3_pull_run.py` sha256 `3f39260b6a19547c`, `p3_pull_analyse.py`
  `ea51a38c8667d3c7`, `v3_run.py` `dc0b48e7ce4981e5` (unchanged). Smoke jobs 1243007 (Lingshu) and 1243008 (Qwen3-VL),
  `results/p3pull_smoke_20261111T034206Z_<perceiver>`.

## 3. Checks (any failure stops the analysis and is reported)

- For each perceiver and set, the (image, pair, kind) set of real B decision records equals the reference's, with
  12 blank records.
- Reported, not gating: hit-max-tokens share, share of outputs with a parsed letter (B_direct), share with reader
  mass < 0.5, median decide mass, median output length.

## 4. Quantities

Per set: slide-cluster bootstrap 95% CI (10,000, `confirm_analyse` seed). Pooled over D1 D2 D3 N4: mean of per-set
values, with clusters resampled within each set (`p2_c2_analyse.boot_ci`, 10,000, seed 20261109). N1 is reported
separately (uninformative for Patho-R1).

- **B accuracy** (Qwen3-4B decision, order-averaged per pair; as all earlier runs) and B_direct (the perceiver's own
  letter).
- **B option pull** (P1 of `prereg_20261023_confirm_neutral_subq.md` §6, `v2_analyse.per_image`), and blank pull.
- **Paired, per image:** Δacc = acc(P) − acc(Patho-R1), Δpull = pull(P) − pull(Patho-R1).

## 5. Rules (fixed at approval)

For each new perceiver P, on the pooled values:

1. **At least as strong:** pooled Δacc lower CI bound > −0.05. If not, P is reported as **uninformative**: pull in a
   weaker perceiver does not answer §1, as with 72B. Rules 2–3 are then not read.
2. **Pull persists:** pooled pull(P) lower CI bound > 0.
3. **Pull small:** pooled pull(P) upper CI bound < half of Patho-R1's pooled pull (0.056 / 2 = 0.028).

Reading: (2) and not (3) means "pull persists". (3) and not (2) means "pull small". Both means "persists but small".
Neither means inconclusive. Δpull with CI is also reported, as a description, not as a rule.

What follows for the project (stated now):
- **Pull persists** in at least one P that is at least as strong → question-blind keeps its motivation. Phase 2
  continues (reasoner side).
- **Pull small** in every P that is at least as strong → the option-leak motivation weakens. Discuss with the prof
  before more phase-2 work. Candidate reframings: misleading-options robustness, or small-perceiver deployments.
- Both P uninformative → no conclusion on §1.

## 6. Expectation, stated now

Both P are at least as strong (rule 1 passes), and pull persists (rule 2) but is smaller than Patho-R1's on
average. Reason: Qwen2.5-VL-72B, a larger general model, also had pull > 0. Option anchoring in VLMs is not known to
vanish with scale. Patho-R1's RL training on multiple-choice answers may make it unusually option-driven, so a
general or medical model could pull less.

## 7. Limits

- Two perceivers, dev sets only. D1–D3 have been analysed many times.
- "Stronger" is judged on these sets with one decision pipeline (Qwen3-4B on the perceiver's text). A perceiver whose
  text is long or off-format may score lower here for reasons other than perception. B_direct is reported as a
  check.
- Pull is measured through a text reader (Qwen3-4B on the stripped text). A perceiver whose stripped text keeps less
  class information shows less pull for that reason too. Reader mass and output length are reported.
- Patho-R1 uses the PathAgent system prompt it was evaluated with. The new models get the same prompt, which was not
  written for them.

## 8. Deviations

1. **(2026-11-11) Lingshu-32B dropped; Qwen3-VL-32B is the only new perceiver.** User decision, during the smoke and
   before any accuracy or pull was read. The reason is GPU budget: Lingshu needs 2 × A100 (about 112 GB measured), and
   the user keeps at most 2 A100 busy so other work can run. The Lingshu smoke (job 1243007) was cancelled while
   running D1 (5/8 images perceived); its partial output is not analysed. §5 is read for Qwen3-VL alone. "Pull small
   in every P at least as strong" now means in Qwen3-VL. Limit: one new perceiver, a general (not medical) model.
   The Qwen3-VL smoke (job 1243008) was moved to 1 × A100 before it started, to test whether one GPU fits. Full run:
   `scripts/p3_pull_array.sbatch`, one job per dataset (same code; only the job split differs).

**Run log (not a deviation).** Qwen3-VL smoke 1243008 completed 2026-11-11 (1:18 h, 1 × A100). Defect checks, read
by hand, no accuracy or pull read: loaded class Qwen3VLForConditionalGeneration; 0 empty outputs; 0 hit max tokens;
real B decide mass < 0.5 in 1 / 320 records; ~100 s per image. Not gating (§3): Qwen3-VL never writes an `<answer>`
tag, and the share of B records with a parsed direct letter is lower than Patho-R1's (D1 71%, N1 84% vs Patho-R1
N1 > 99%), so B_direct is less complete for it. Passed → full run job 1243251 (`--array=0-4%2`, 1 × A100 each),
`results/p3pull_20261111T060115Z_qwen3-vl-32b`.

**Run log (not a deviation).** Full run job 1243251 completed 2026-11-11 10:41 UTC, all 5 tasks exit 0; §3 checks
passed. Rule 1 fails for Qwen3-VL (pooled Δacc −0.119 [−0.173, −0.062]) → uninformative. Report:
`docs/report_20261111_pull_perceivers.md` (zh: `_zh.md`).
