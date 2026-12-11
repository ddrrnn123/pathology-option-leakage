# Prereg: phase-2 test on N5 / N6, one run (2026-11-11)

Status: **Frozen 2026-11-11 (user approval, all recommendations as drafted).** N5 / N6 are not prepared. No model
has been called on them and no image has been looked at. The design, quantities and rules below are fixed. The run happens **once**,
after the pull-perceiver check (`docs/prereg_20261111_pull_perceivers.md`) has reported (user decision 2026-11-11).
Any change is a deviation (§8).

## 1. Question

On dev data (D1 D2 D3 N4), one question-blind method was well above B in an exploratory analysis
(`scripts/explore_bc_fusion.py`, not preregistered, chosen after looking):

| pooled dev, arm − B | estimate [95% CI] |
|---|---|
| BCxT (prereg candidate 5) | +0.007 [−0.025, +0.045] |
| **BCxT-cal** (blank-prior calibration) | **+0.078 [+0.048, +0.108]** |
| MEAN(BCxT-cal, FX-L72) | +0.062 [+0.033, +0.092] |

The dev numbers are optimistic. The arm was chosen after seeing results, D1–D3 have been analysed many times, and
every dev set is class-balanced. **Do these methods beat B on organs and tasks never used in development?** That
test is what the survey prereg (§1) set aside N5 / N6 for: run once, on B and at most 2 methods fixed in advance.

## 2. Data (rules fixed in `prereg_20261108_survey.md` §2; magnification decided 2026-11-11)

- **N5:** CRC-HGD (`0_DATASET/CRC_HGD`), colorectal adenocarcinoma, WHO grade G1 / G2 / G3, **10×**, 800 × 800
  images. Normal and mixed images are not used.
- **N6:** Databiox (`0_DATASET/Databiox_IDC`), breast IDC, Nottingham grade G1 / G2 / G3, **20×**.
- Per class, 40 images round-robin over specimens (`confirm_prep.round_robin`, seed 20261108). Long side resized to
  1024. One cluster = one specimen. Option positions balanced as in v1 §3 (`removed_pair`, swap fields as v3_prep).
- **Purity check (survey §2):** the user looks at the contact sheets (8 images per class) **before any model call**.
  An image is excluded only for being off-tissue or unreadable, never for its grade. Exclusions are logged.
- Question: `confirm_run.question` ("This is an H&E-stained image of a <organ> biopsy. What is the most likely
  diagnosis?"). Class names: N5 "Well / Moderately / Poorly differentiated adenocarcinoma"; N6 "Invasive ductal
  carcinoma, Nottingham grade 1 / 2 / 3". DX lexicon as survey §5.
- **3 classes:** every image has 2 truth pairs (4 ordered versions) and 1 removed pair (2 orders). BC uses 3
  cyclic class orders (letters A–C).

## 3. Arms (all code as on dev, unchanged; only the dataset is new)

Perceiver Patho-R1-7B everywhere.

- **B** (baseline): PathAgent mode B → Qwen3-4B decide (`v3_run` perceive + decide). B-direct reported.
- **Method 1, BCxT-cal:** `p2_bc_run.py` as frozen (sha `f72f73c6d44c586b`, deviation 1 prefill). Class probabilities
  averaged over the 3 orders and 8 D4 views. Then p_cal(c) ∝ p(c) / p_blank(c), where p_blank is the same quantity
  on the set's gray (128) image. For an offered pair (x, y): pA = p_cal(x) / (p_cal(x) + p_cal(y)). It uses no label
  and no test image other than the one being decided.
- **Method 2, MEAN(BCxT-cal, FX-L72):** pt = (pt_BCxT-cal + pt_FX-L72) / 2, where FX-L72 is the FX-L evidence
  (Patho-R1, one fixed set per dataset) decided by Qwen2.5-VL-72B text-only (`p2_rx_run` prompt and scoring).
  - The FX-L set is written per survey §3: Qwen3-4B, `QUERY_WRITER` with all 3 classes, greedy, once, DX-checked,
    shown to the user and frozen before any perceiver call. Writing it needs no image.
- **Ablations, reported, not tested** (same calls, no extra runs): BCxT (uncalibrated), FX-L72 alone, FX-L (4B).
- Blank control for every arm, as on dev.

**Frozen FX-L sets** (SLURM 1243118, Qwen3-4B greedy, written once; `data/test_v4/fx_sets.json`, read-only,
sha256 `cb4193820e47d369`; shown to the user and frozen as written 2026-11-11):

| # | N5 colorectal adenocarcinoma | N6 breast IDC |
|---|---|---|
| 1 | What is the appearance of the nuclei in the cells? | What is the architecture of the tumor cells and their relationship to the surrounding stroma? |
| 2 | What is the pattern of cell arrangement in the image? | What is the degree of nuclear pleomorphism and mitotic activity? |
| 3 | What is the degree of cellular pleomorphism observed? | What is the presence and extent of intraluminal necrosis? |
| 4 | What is the presence or absence of intracellular mucin? | What is the pattern of tumor cell infiltration into the surrounding tissue? |
| 5 | What is the relationship between the tumor cells and the surrounding stroma? | What is the presence of lymphovascular invasion? |
| 6 | What is the presence of necrosis in the lesion? | What is the presence of comedo-type necrosis? |

DX and option-letter checks pass for all 12. Noted, not fixed (as N1 / N4 on dev): N5 asks nothing direct about
gland formation, the WHO grade criterion. N6 covers pleomorphism and mitoses but not tubule formation, and asks
twice about necrosis. This can weaken FX-L, and so method 2. Method 1 does not use these questions.

## 4. Checks (any failure stops the analysis and is reported)

- Every image has all records for every arm (B 6 versions, BC 3 orders × 8 views, FX-L 6 questions).
- BC / BCxT-cal decisions are identical for both orders of a pair.
- FX-L pull = 0 (|image pull| < 0.005), as dev.
- The analysis script runs on dev records first and reproduces the dev numbers in §1 exactly.

## 5. Quantities and rules (fixed at freeze)

Accuracy as dev: per (image, unordered truth pair), P(truth) averaged over both orders, correct if > 0.5. Image
accuracy = mean over its pairs. Specimen-cluster bootstrap, 10,000 resamples, seed 20261111. **Pooled = mean of
N5 and N6**, clusters resampled within each set.

- **Informative:** a set with B accuracy < 0.65 is flagged uninformative (survey §4). It stays in the pool, and the
  pooled result is also reported without it.
- **Primary, two tests (Bonferroni, 97.5% CIs):**
  - H1: pooled BCxT-cal − B > 0, i.e. lower 97.5% bound > 0 → "**BCxT-cal beats B**".
  - H2: pooled MEAN(BCxT-cal, FX-L72) − B > 0, the same way.
- **Also reported:** non-inferiority (lower bound > −0.05) for each method; per-set differences with 95% CIs; the
  ablations − B; B-direct; B option pull (P1); blank class probabilities; per-class accuracy.
- **Class prevalence (secondary):** accuracy reweighted to each source's 10× / 20× class distribution (image counts
  N5 245 / 210 / 97, N6 43 / 61 / 48). It checks whether the gain depends on balanced test sets.

What follows (stated now):
- H1 holds → BCxT-cal is the paper's main method: zero option pull by construction, cheaper than B, and more
  accurate on unseen organs.
- H1 fails but non-inferiority holds → the claim falls back to "removes the option leak at no accuracy cost".
- Both fail → the dev gain did not transfer. Report it as such, with no further tuning on N5 / N6.

## 6. Expectation, stated now

The gain shrinks from dev (+0.078). On grading tasks the calibration prior matters more (a gray image tends to look
like one grade), so H1 is likely on one of the two sets, and uncertain pooled. Method 2 is near B or above.
Reweighting to natural prevalence cuts BCxT-cal's gain.

## 7. Limits

- Both test sets are 3-class grading tasks, so the test says nothing about category-type tasks (survey §7).
- Few specimens in N5 G3 (23), so CIs are wide.
- Method 2 needs a 72B model for text decisions. That is a cost, not a contamination: the 72B never sees an image.
- The blank prior is one gray image per set. Its sensitivity (other gray levels) is not tested here.
- Patho-R1 training corpus (arXiv 2505.11404 v2, §3.1 and App. A, checked 2026-11-11): CRC-HGD, Databiox,
  LungHist700 and UniToPatho are not named. SICAPv2 is used for evaluation only. The paper states no deduplication
  against benchmarks. Its pretraining includes PubMed Central figures (PathCap), Quilt-1M (YouTube / Twitter / LAION)
  and PathGen (TCGA), so indirect overlap cannot be ruled out. The same holds for every dev set.

## 8. Procedure

1. Freeze this prereg (user). Write the N5 / N6 entries (task config, DX lexicon), the prep code and the analysis
   code. Test the analysis on dev records (§4).
2. Prep N5 / N6 → contact sheets → user purity check.
3. Write the FX-L sets → user sees them → freeze read-only.
4. Smoke (`--limit 2`, defects only) → full run: B, FX-L perceive, BC; decide with 4B and 72B.
5. Analysis once → report.

## 9. Deviations

1. **(2026-11-11) Order of §8 steps 1–2.** Prep (`scripts/v4_prep.py`, `scripts/v4_tasks.py`) ran before the run and
   analysis code were written, so the user's purity check could start early. Prep makes no model call and no outcome
   exists. Prep facts, logged before any model call:
   - N5: 120 images (40 per class), 87 specimens. 16 archive numbers occur under two grades. The cluster is the
     archive, so such a specimen is one cluster across classes (more conservative). 1 file dropped: its name says 10×
     but it sits in a 20× directory.
   - N6: 120 images, 113 specimens. 20× candidates per class are 43 / 63 / 49 (survey said 43 / 61 / 48; the
     difference is files whose names the survey's count did not parse). Two acquisition sizes, 4032×3024 and
     1276×956, with small share 8 / 14 / 12 of 40 for G1 / G2 / G3. Possible acquisition confound, reported.
   - Contact sheets written.
2. **(2026-11-11) Purity check: automatic, label-blind QC in place of the by-eye check** (survey §2). The user is
   not a pathologist and asked for an automatic check (approved 2026-11-11). Rule (`scripts/v4_qc.py`, fixed before
   any N5 / N6 metric was computed): at 512 px, tissue fraction (HSV saturation > 0.08) ≥ 0.5, and Laplacian-variance
   sharpness ≥ the minimum over all dev images (143.6, N4). Thresholds come from dev only
   (`data/test_v4/qc_thresholds.json`). Dropped images are not replaced. Noted: 11 / 112 D1 images and 2 / 160 N1
   images are below 0.5 tissue, so this rule is stricter than dev acceptance.
   **Result: 0 of 120 dropped on N5 (tissue min 0.71, sharpness min 251) and 0 of 120 on N6 (0.61, 355).** No image
   was looked at.
3. **(2026-11-11) Arm A is perceived as well** (free description, 1 call per image). `p2_rx_run.run_one`, which is
   unchanged, skips an image that has no A record. A is not an outcome. Code: `scripts/p4_test_run.py` (wrapper:
   v3_run perceive / decide, p2_bc_run, p2_rx_run, all unchanged) and `scripts/p4_test_analyse.py`, both written
   before any N5 / N6 output. The `dev` mode of the analysis reproduces prereg §1 exactly: pooled BCxT-cal − B
   +0.0781 [+0.0478, +0.1083], MEAN − B +0.0621 [+0.0328, +0.0916], BCxT − B +0.0073, FX-L − B −0.0683. The
   B-pull / FX-pull path was tested on the N4 v3 records (B pull 0.0346, FX pull check passed). For 3 classes, BC's
   letter normalisation includes the unused letter D: `p2_bc_analyse.class_probs`, unchanged.
   sha256: p4_test_run `c118a9ec39c6eb92`, p4_test_analyse `0199016f57af4419`, v4_tasks `17e3ae6c0c812daf`,
   v4_prep `bf5e0a50c379548f`, v4_qc `b9fcc169c2ccd8b1`, v4_write_fx `8256a93727453da5`.

**Run plan / approval (2026-11-11, not a deviation).** User pre-approved: after the Qwen3-VL pull run finishes and its
analysis checks pass, submit the test smoke (`--limit 2`, own directory `results/p4test_smoke_<UTC>`); if the smoke
passes the defect checks, submit the full test run (`results/p4test_<UTC>`). Jobs via `scripts/p4_test.sbatch`
(stages perceive decide4b bc on 1 × A100, then rx on 2 × A100 with afterok dependency). Smoke defect checks, read
by hand with no accuracy read: every stage exits 0; perceiver outputs non-empty, hit-max share reported; Qwen3-4B
decide mass median ≥ 0.5 per set; BC letter mass median ≥ 0.5 per set (the BC smoke gate); 72B decide mass median
≥ 0.5 per set; no missing records. `p4_test_analyse.py` is not run on the smoke. It is run once, on the full run.

**Run log (2026-11-17).** Smoke `results/p4test_smoke_20261111T171326Z` (jobs 1244105 / 1244106) passed the defect
checks on 2026-11-12. The first full submission (1245505 / 1245506, 2026-11-12) was cancelled while still pending,
because the group needed the GPUs. It never started and wrote no output. It was resubmitted unchanged on 2026-11-17 as
jobs 1263714 → 1263715 → `results/p4test_20261117T170804Z`. Both jobs exit 0 on ai-gpu11, and the logged sha256
values equal the frozen ones above. `p4_test_analyse.py` (sha `0199016f57af4419`) was run once on this directory.
- Checks: 240 / 240 units on each set, 0 missing, FX pull 0.
- **H1 holds:** pooled BCxT-cal − B +0.0833 [97.5% +0.0127, +0.1485].
- **H2 fails:** MEAN − B −0.0437 [−0.0931, +0.0050]; not non-inferior either.
- N6 is uninformative (B 0.529). Informative only (N5): BCxT-cal − B +0.0708 [−0.0081, +0.1435].
- Report: `docs/report_20261117_test_n5n6.md` (+ `_zh`).
