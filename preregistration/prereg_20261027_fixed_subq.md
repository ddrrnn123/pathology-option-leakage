# Pre-registration v2: fixed, option-independent sub-questions (2026-10-27)

**Status: final text, 2026-10-27. Every design choice was made by the user in session on 2026-10-27.
Before the full run: smoke run (defects only), then user approval. No v2 outcome had been seen when
this was written.** Deviations go in §10.

## 0. Why v2 exists (honest provenance)

v2 was designed **after** we saw the interim outcome of the confirmatory study
(`docs/prereg_20261023_confirm_neutral_subq.md`, run `results/confirm_interim_20261027T034142Z`).
v1 is reported unchanged. Its result is the motivation for v2:

- In v1, Qwen3-4B wrote one sub-question set **per offered option pair**. FL's option pull on
  SICAPv2 × Patho-R1 was 0.098, larger than B's 0.037 (B − FL = −0.061 [−0.106, −0.024]), so H1 was
  not supported. On a blank image, FL pull was 0.38: every pair that contained NC read as NC 1.00.
  The sub-questions for cancer-only pairs presupposed malignant features ("the appearance of the
  nuclear atypia", "degree of pleomorphism", "presence of necrosis").
- So the sub-question channel carries the hypothesis. Radhakrishnan et al. 2023 assumed that it
  does not (§2: isolation works "so long as the subquestions do not contain the biasing features").
- The exploratory Q/A split (`results/explore_qa_split_20261027T050332Z`, not pre-registered)
  re-read the same FL evidence three ways:

  | option pull | Patho-R1 · SICAPv2, real | blank | 72B · UniToPatho, real (uninformative cell) | blank |
  |---|---|---|---|---|
  | Q + A (reproduces v1 analysis) | 0.098 | 0.385 | 0.142 | 0.136 |
  | answers only | 0.108 | **0.319** | 0.119 | **0.016** |
  | questions only (no image) | 0.163 | 0.164 | 0.159 | 0.158 |

  Two channels, both present:
  1. The question text alone reveals the options (≈ 0.16 on both datasets).
  2. The answers follow the questions. Patho-R1 confirms presupposed features even on a blank
     image (0.32). 72B does not on blank (0.02), but on real images its answers still carry 0.12,
     plausibly because the questions choose *which* features get described.

  A fixed set removes both by construction, because the answers then depend only on the image
  and the fixed questions. This motivates v2; it is not evidence for v2's own claims.

Because v2 was designed after seeing v1, **its claims rest on a fresh replication set (§2, D3).**
The re-use of v1 images (D1/D2) is for a paired comparison with v1's B and FL only.

## 1. Claims under test

- **H1' (no option channel; both FX arms).** With one fixed sub-question set per task, the perceiver's evidence
  does not depend on the offered options. By construction its option pull is 0. This is checked,
  not tested: the reader must read identical evidence identically across versions.
- **H2' (image-driven).** FX swap-follow − B swap-follow: lower 95% CI bound > −0.05.
- **H3' (accuracy cost, estimated).** FX − B accuracy with a 95% CI, for FX-L and FX-G each; FX − FL(v1) as well.
- **H4' (fabrication).** Share of blank-image FX answers that contain histology terms vs that state
  that no tissue is visible; hand-checked.

## 2. Data

- **D1, D2:** the same images as v1 (UniToPatho test, SICAPv2 test, 28 per class); paired with v1
  records.
- **D3 (fresh replication; user chose this 2026-10-27):** SICAPv2 `partition/Test/Train.xlsx` slides (disjoint from
  the test slides). Same filters as v1 §10.1 (single label, tissue ≥ 0.5, labelled pattern ≥ 25%),
  28 per class, round-robin over slides, seed 20261027. Built by `scripts/v2_prep_d3.py`
  (`data/confirm_v2/sicapv2_d3/`). Result: 112 images from 83 slides; G5 from 13 slides. Slide
  overlap with the v1 test slides: 0; image overlap with v1 D2: 0.

## 3. The one design change: fixed sub-questions (two arms, decided by the user 2026-10-27)

There is one set per **task** (dataset = organ + differential). It is used for every image and every
version, and never depends on the offered pair. The two arms differ only in who writes the set:

- **FX-L (LLM-written).** Qwen3-4B sees the diagnostic question and the **full differential**
  (all four classes). The prompt is v1's `QUERY_WRITER` unchanged, except that `Choices:` lists all
  four classes. Up to 6 questions, greedy, written once.
- **FX-G (guideline-written).** 6 open-ended questions per task, drafted from WHO (colorectal) and
  ISUP Gleason (prostate) criteria: `docs/fixed_subq_guideline.md`. They were written by
  Claude and are not pathologist-reviewed [CHECK].

Both sets were **frozen 2026-10-27** in `data/confirm_v2/fx_sets.json` (read-only; sha256 of the
frozen file `ccc97475803d4885`, which every v2 job prints; sha256 before the freeze stamp
was added `0f269f6d14352840`). The user reviewed them first. FX-L was kept as
generated, although it is worded towards malignancy ("nuclear atypia", "dysplastic changes",
"vascular invasion"). Such wording is not a defect under §3, and it is the honest LLM baseline. FX-L − FX-G (accuracy,
swap-follow, blank) is reported with CIs: does it matter who writes the questions?

Perceiver body: v1's FL body, verbatim. Evidence = Q/A list, as v1 FL. Everything downstream is
v1's: strip with `OPTION_LETTER` (§10.5), reader, decide, cluster bootstrap.

Check before any image is run: the frozen set names no diagnosis (v1 DX lexicon). The set is also
shown to the user. It is not edited after that, except to fix a defect (for example, it names a
diagnosis), and any such edit is logged.

## 4. Perceivers (user chose option a, 2026-10-27)

**Qwen2.5-VL-72B primary**: in v1 FL it refused on a blank image in about 42/44 answers.
**Patho-R1-7B secondary**: it is PathAgent's perceiver, and in v1 FL it fabricated on blank 25/29.
Reasoner and reader: Qwen3-4B, thinking off, greedy (as v1).

### Run matrix

| data | perceiver | images | arms run in v2 | arms reused from v1 (`results/confirm_20261023T081336Z`) |
|---|---|---|---|---|
| **D3** | 72B | all 112 | B, A, FX-L, FX-G | — |
| **D3** | Patho-R1 | all 112 | B, A, FX-L, FX-G | — |
| D1, D2 | Patho-R1 | all 112 | FX-L, FX-G | B, A, FL perceiver records |
| D1, D2 | 72B | the v1 72B subset (56) | FX-L, FX-G | B, A, FL perceiver records |

Real images (8 versions each, as v1), swap (as v1) and blank (12 ordered pairs). The decide stage
re-scores **every** arm, reused v1 arms included, with the same reader, decide prompt and §10.5
strip, so that all arms in a cell are scored by identical code. BQ is not carried over (v1 §10.6).

Note: 72B on UniToPatho was uninformative in v1 (B reasoner accuracy 0.613 < 0.65). So the 72B
cells that count are D2 (pending in v1) and D3.

## 5. Outcomes

Same definitions as v1 §6. Added: **P(true)**, the mean reader probability of the true class on
truth-containing versions, i.e. how informative the evidence is about the image.

## 6. Decision rules (fixed)

- A cell is informative if B accuracy ≥ 0.65 (as v1).
- H1' passes if FX reader pull = 0 within numerical noise (|pull| < 0.005). Otherwise it is a
  pipeline defect: stop and inspect.
- H2' and H3' are reported as estimates and CIs on D3 (primary) and D1/D2 (paired, secondary).
  "FX keeps accuracy" is claimed only if FX − B ≥ −0.05 on the point estimate in every
  informative D3 cell. The CI is reported and no non-inferiority is claimed.
- Both outcomes are results. Nothing in the design changes after v2 data are seen.

## 7. Cost

FX calls = images × 6 (+ blank 6). D1+D2+D3 ≈ 336 images ≈ 2,000 calls per perceiver; B on D3 adds
8 calls per image. Roughly 1–2 GPU-h for Patho-R1 and 4–6 GPU-h for 72B, plus the reader.

## 8. Known limitations

FX-L's wording is tilted towards malignancy (see §3). Comparing FX-L with FX-G measures exactly this.

The sub-question set is written by an LLM. A fixed set may still encode a general prior, for
example ask more about malignancy than about benign features; it cannot follow the options, but it
can tilt all answers the same way. This is reported via P(true) per class. Two organs. The
pathologist review of the set is not available.

## 9. Procedure

Smoke run: 4 images per class on D3, both perceivers. Defects only (parse, truncation, crash,
empty evidence); no outcome is computed. Then user approval, then the full run, sharded. Results go
to `results/v2_<UTC>/`, never overwritten.

## 10. Deviations

(none yet)

**Analysis code (not a deviation; written 2026-10-27 while the full run was queued, before any v2 full-run
output existed).** `scripts/v2_analyse.py`. Operational choices made there:
- H1' passes per FX arm and cell only if every image's pull and the blank pull are each < 0.005 in absolute
  value (stricter than the cell mean).
- H4' counts each blank-image FX answer (one per sub-question) with v1's `HISTO` keywords and a fixed
  "no tissue visible" keyword screen (`NO_TISSUE`); the hand check (`<run>/h4_handcheck.md`) decides.
- P(true) per class is the plain mean over that class's images (no CI).
- Validation: on v1 records the script reproduces v1's accuracy, pull, swap-follow, blank and collapse values
  exactly; with v1 FL / B records relabelled as FX it fails H1' and gives FX − FL = FX-G − B = 0. On the smoke run
  only structure was checked (FX max per-image |pull| = 0.000 for both perceivers); no outcome was looked at.
