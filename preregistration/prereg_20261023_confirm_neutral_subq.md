# Pre-registration: confirmatory study — neutral sub-questions (2026-10-23)

Written **before** any confirmatory data. Builds on the pilot
(`docs/pilot_20261022_blind_perception.md`, incl. its Correction) — the pilot's
data are exploratory and are **not** reused here. Deviations go in §10 with the
defect evidence; outcomes are never looked at to justify a change.

## 1. Claims under test

- **H1 (primary, faithfulness).** With the image held fixed, the morphology a
  question-aware perceiver reports moves towards whichever options it is
  offered (*option pull*); with neutral sub-questions it moves much less.
- **H2 (image-driven).** On a swapped image, neutral sub-questions follow the
  image at least as often as the question-aware design.
- **H3 (cost, estimated, not tested).** Accuracy difference FL − B with a 95%
  CI. No non-inferiority claim (the pilot's −4 pt would need > 10⁴ items).
- **H4 (mechanism, 2×2).** Whether the reduction in pull comes from hiding the
  question, from decomposition, or both.

## 2. Data (both unseen by any earlier run)

**D1 — UniToPatho test split** (`test_wsi.txt`, colorectal polyps; 4 classes
NORM / HP / TA / TVA as in the pilot). 28 images per class, 112 total.
Available test ROIs: HP 14 (8 slides), NORM 28 (6), TA 142, TVA 64. HP uses 2
non-overlapping blocks per ROI; other classes 1 block per ROI, round-robin over
slides. Block choice and resizing as in the pilot (2048² → 1024², highest
tissue fraction on a 5×5 grid; for HP the top-2 non-overlapping blocks).

**D2 — SICAPv2** (prostate biopsies, Mendeley 10.17632/9xxm58dvs3.2, CC BY 4.0,
512² patches at 10×). Classes: non-cancerous (NC), Gleason pattern 3, 4, 5.
Only patches with a **single** label; only the dataset's own **test
partition**; 28 per class, round-robin over slides, fixed seed. Images used at
native 512².

Option wording — D1: "Normal colonic mucosa", "Hyperplastic polyp", "Tubular
adenoma", "Tubulovillous adenoma"; D2: "Benign prostatic tissue",
"Prostatic adenocarcinoma, Gleason pattern 3" / "… 4" / "… 5". Question: "This
is an H&E-stained image of a {colorectal | prostate} biopsy. What is the most
likely diagnosis?"

Contamination: whether either dataset is in Patho-R1's or Qwen2.5-VL's
training data is unknown [CHECK]; reported as a limitation.

## 3. Question versions (the core of the design)

Every image (true class t, distractors d1–d3) is asked **8 versions**: the
ordered pairs (t, d) and (d, t) for each d (6), plus one **correct-removed**
pair (dᵢ, dⱼ) in both orders (2), dᵢ, dⱼ rotated across images so every pair
of distractors is used equally. The image is identical across versions;
only the question changes.

**Swap**: for one distractor d* per image (rotated), an image of class d* from
a different slide, asked with (t, d*) and (d*, t).
**Blank**: uniform gray at the dataset's image size, asked with all 12 ordered
pairs of the 4 classes.

## 4. Models

Perceivers: **Patho-R1-7B (primary)**; **Qwen2.5-VL-72B-Instruct
(secondary)** on a stratified half (14 per class per dataset), because of cost.
Qwen2.5-VL-7B is dropped (uninformative in the pilot). Reasoner and evidence
reader: Qwen3-4B, thinking off. Greedy decoding throughout. Perceiver system
prompt: PathAgent's, verbatim.

## 5. Arms (2 × 2 + reference)

| | no decomposition | decomposed into sub-questions |
|---|---|---|
| **perceiver sees question + choices** | **B** — PathAgent mode B, verbatim body | **BQ** — question + choices, then one sub-question to answer |
| **perceiver does not** | **A** — mode A description (reference; pull = 0 by construction) | **FL** — one sub-question only |

Sub-questions: written by Qwen3-4B from question + choices, as in the pilot
(same prompt), one set per ordered pair, ≤ 6. BQ and FL use the **same**
sub-questions, so they differ only in whether the perceiver sees the question.
Perceiver answer bodies: FL `"Question: {sq}\n\nAnswer briefly, based only on
what is visible in the image."`; BQ `"Question: {q}\nChoices: {c}\n\n
Sub-question: {sq}\n\nAnswer the sub-question briefly, based only on what is
visible in the image."`. Sub-question answers: max 512 new tokens (pilot: 384
truncated 2%). FL answers depend only on (image, sub-question) and are
computed once per pair.

## 6. Outcomes

**Evidence reader.** The evidence is stripped (answer tags removed; every
sentence naming a diagnosis removed — D1 lexicon as in the pilot; D2 lexicon:
gleason, pattern 3/4/5, adenocarcinoma, carcinoma, cancer, malignan, benign).
For FL/BQ the evidence is the sub-question/answer list. Qwen3-4B is shown the
stripped evidence and **all four classes** (letters A–D) and asked which the
evidence best describes; first-token probabilities over A–D, run in forward and
reversed class order and averaged → implied distribution q(c).

- **P1 option pull (primary, H1).** For image i, arm, and each distractor c:
  pull(c) = mean q(c) over versions offering c − mean q(c) over versions not
  offering c. Image pull = mean over the 3 distractors; arm pull = mean over
  images. Test: pull(B) − pull(FL), 95% CI by slide-level cluster bootstrap
  (10,000 resamples, seed 20261023).
- **P1-blank.** The same pull on the blank image, unit = class over the 12
  ordered pairs. Descriptive; any pull here is pure question leakage.
- **P2 accuracy (H3).** Reasoner answer (P(A) vs P(B)) on the 6
  truth-containing versions; per unordered pair, P(truth) averaged over the two
  orders, correct if > 0.5. FL − B with cluster-bootstrap CI. Also B-direct
  (perceiver's own letter).
- **P3 swap-follow (H2).** Share choosing d* on the swap image (orders
  averaged); FL − B with CI.
- **P4 2×2 (H4).** Blinding effect pull(BQ) − pull(FL); decomposition effect
  pull(B) − pull(BQ); each with CI.
- **P5 collapse.** Reasoner agreement with B-direct; correction rate when
  B-direct is wrong.
- **P6 blank fabrication.** Share of blank-image B / BQ / FL outputs with
  histology terms (pilot lexicon + D2: gland, cribriform, lumen, basal cell).
  Hand-check of 12 B outputs (the pilot's keyword "blank" count was wrong).

## 7. Decision rules (fixed)

- **Informative cell**: a (dataset, perceiver) cell enters H1–H4 only if B
  accuracy ≥ 0.65. Otherwise it is reported as uninformative.
- **H1 supported**: pull(B) − pull(FL) > 0 with the 95% CI excluding 0 in at
  least one informative D × Patho-R1 cell, and the point estimate positive in
  every informative cell. **Not supported** otherwise — reported as such.
- **H2**: report the CI of FL − B swap-follow; "at least as image-driven" only
  if the lower bound > −0.05.
- **H3**: report only the estimate and CI.
- No prompt or design change after seeing outcomes. Both outcomes are results.

## 8. Procedure

Prep (CPU) → smoke on 4 images per dataset (defects only) → full run, sharded
across GPUs → analysis → report. Results in `results/confirm_<UTC>/`, never
overwritten.

## 9. Known limitations

Two organs, 2-option items, few slides in some D1 classes (NORM 6, HP 8) —
cluster CIs will be wide; HP blocks are paired within ROI; the evidence reader
is an LLM (validation by a pathologist would strengthen P1); 72B on half the
images.

## 10. Deviations

All before any confirmatory perceiver run; no outcome seen.

1. **D2 purity filter** (2026-10-23, on visual check of the first sample): many
   SICAPv2 "cancer" patches were mostly benign stroma or background — mask
   check on 13 patches: labelled pattern covered 1–17% of pixels. Added: tissue
   fraction ≥ 0.5 for all classes, and labelled-pattern pixels ≥ 25% for
   G3/G4/G5. Mask codes are 3/4/5 = G3/G4/G5 (the dataset readme's 1/2/3 is
   wrong). Pool after filter: NC 320 patches / 6 slides, G3 98 / 10, G4 164 /
   9, G5 53 / 4. D2 now spans 26 slides; G5 comes from 4 slides — cluster CIs
   for D2 will be wide.
2. 72B swap-follow is computed only on items whose swap image is also in the
   72B subset (the swap image's call is reused, not re-run).
3. **72B batch size on D1** (2026-10-23, smoke job 1173465): Qwen2.5-VL-72B ran
   out of GPU memory at perceiver batch 16 on 1024² images (vision-encoder
   attention mask over 16 images, 7.15 GiB). D1 72B now runs at batch 4
   (`--batch 4`); all else unchanged. Engineering only; greedy decoding, no
   prompt change. Smoke otherwise found no defects: 0 truncations in any arm;
   B-direct parsed on 32/32 real 72B items (the 12 unparsed are blank-image
   refusals, a valid outcome); reader mass ≥ 0.85; low decide mass (< 0.5) on
   13/176 Patho-R1 and 28/144 72B records, mostly arm A ("None …"/"The …"),
   handled by the pre-specified renormalisation pA/(pA+pB), as in the pilot.
4. **GPU type pinned to A100** (2026-10-26). In the full run, jobs that
   landed on L40 (44 GB) nodes ran out of GPU memory: D1 Patho-R1 shards 1–3
   (jobs 1173678–80, batch 16 on 1024² images) and D2 72B (1173687). Jobs on
   A100 80 GB finished. `confirm.sbatch` now requests `gpu:a100:1`, and the 72B
   job requests `gpu:a100:2`. The failed shards were resubmitted unchanged
   (1185288–91); they resume by record key, and the decide jobs are 1185292–93.
   Engineering only: same batch sizes, prompts and decoding. No outcome was
   looked at before this change. This deviation was made after the other
   shards had finished.
5. **Option-letter stripping fixed** (2026-10-27, before any reader or decide
   output existed; jobs 1185292/93/97/98 were held for it). §6 removes answer
   tags and diagnosis sentences, and the code was also meant to drop sentences
   naming an option letter. That third rule never fired. Its pattern
   `\b[AB]\.\s` needs a space after "A.", but the sentence split had already
   consumed that space. Format check on the two complete cells
   (`results/confirm_interim_20261027T034142Z`), stripped evidence still
   carrying the perceiver's letter:
   - 72B, UniToPatho: B 457/460 (`**A.`); BQ 449/460.
   - Patho-R1, SICAPv2: B 33/908 ("the correct answer is B." inside
     `<think>`); BQ 908/908 (see point 6).

   The new rule `OPTION_LETTER` in `scripts/confirm_run.py` drops sentences
   with any of: a letter before `. ) , * ' "` or at the end of a line; a bold
   letter; "answer/option/choice/diagnosis (is) X"; "A nor/or/and B". Tests:
   `scripts/test_strip_dx.py` (15 leak and 7 keep cases from real outputs)
   passes; the old pattern fails 13 of them. An independent token audit of
   every stripped evidence item in both cells and all four arms now shows 0
   leaks. The only bare A/B left are the "A:" label, the article "A" and
   "B cells". FL and A evidence lengths are unchanged. This is a
   format/defect fix: the reader prompt, the arms and the decide step (which
   sees raw evidence, as PathAgent) are unchanged.
6. **BQ non-compliance is reported as a result, not fixed** (decided by
   the user 2026-10-27, before any reader or decide output). With question and
   choices visible, Patho-R1 answers the main question instead of the
   sub-question: its BQ answer is a bare option letter (`<answer>A</answer>`)
   in 5378/5448 calls (0.987) on D2, and in 2121/2308 (0.919) on the D1 records
   so far. 72B: 0/2760. So Patho-R1's BQ evidence carries no morphology; after
   point 5 the median is 62 characters, the sub-question text only. The
   design is unchanged. BQ is not re-defined from the `<think>` text, which
   argues for a diagnosis and would make BQ a variant of B. Analysis rule,
   fixed now: `BQ_letter_only` = share of BQ answers that are a bare letter.
   If it is > 0.5, H4 (P4) is **not testable** for that cell; its numbers are
   reported as descriptive only. H1–H3 do not use BQ and are unaffected. The
   non-compliance rate is itself reported as a finding: the question
   overrides the sub-task.
