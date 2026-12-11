# Pre-registration v3 (survey): how much accuracy does the fixed-sub-question method give up, organ by organ?

**Status: FROZEN 2026-11-08, before any v3 perceiver output.** (Was `docs/prereg_DRAFT_survey.md`.) Supersedes
`docs/prereg_DRAFT_multidataset.md` (the hypothesis-test version of v3, never frozen, never run). The user redirected v3
on 2026-11-08: survey first, then improve accuracy (§1).

Frozen inputs (sha256, first 16 hex): FX-L sets `data/confirm_v3/fx_sets.json` **8ae37aa300ac21bb** (read-only);
runner `scripts/v3_run.py` dc0b48e7ce4981e5; tasks / lexicons `scripts/v3_tasks.py` 7737f94a47edef3f; analysis
`scripts/v3_analyse.py` 989b63603f875ce5. Manifests `data/confirm_v3/{n1,n4}/manifest.json`.

Next: smoke (4 images per class, defects only), the user's approval, the dev run. Deviations after the freeze go in §10.

## 0. Decisions

| # | decision | status |
|---|---|---|
| 1 | Two phases: survey (descriptive), then improvement; **dataset-level** dev / test split (dev: D1–D3, N1, N4; test: N5, N6) | **decided by the user 2026-11-08** |
| 2 | Baseline = B (PathAgent mode B: the VLM sees the question and the options). B-direct (the VLM's own answer letter) reported alongside | as recommended; the user proceeded with it on 2026-11-08 without objection (not an explicit answer) |
| 3 | New datasets: N1 UniToPatho train, N4 LungHist700, N5 CRC-HGD, N6 Databiox (§2) | as #2 |
| 4 | One FX-L set per dataset in phase 1 (improving the sets is phase 2 work) | as #2 |
| 5 | Magnification for N5 / N6 (§2) | **decided by the user 2026-11-11: N5 10×, N6 20×** (as recommended), before N5 / N6 were prepared or looked at |
| 6 | N4 details: 4 classes (aca/scc × well/poor), magnification balanced, no crop | as #2 |
| 7 | FX-L sets kept exactly as written (N4 Q1 flagged by the DX check, §3) | **decided by the user 2026-11-08** |

Carried over from the 2026-11-06 decisions: Patho-R1-7B only (72B uninformative in all 6 v2 cells); arms B, A, FX-L, no
FX-G; decision accuracy primary, threshold-free AUC secondary; up to 40 images per class.

## 1. Purpose and the two phases

**Phase 1 (survey, this pre-registration).** Measure, per dataset, how far the question-blind arms fall below the
question-aware baseline: FX-L − B and A − B in decision accuracy. Descriptive only: estimates with CIs, no
supported / not-supported verdict. The scale-vs-category pair split (findings F19) is kept as a secondary breakdown, to
show where a loss sits.

**Phase 2 (improvement, separate pre-registration later).** Candidate fixes, already suggested by the data:
calibrating the fixed set's class tilt (F11, findings §3.3); better sub-question sets; a writer that is option-blind but
sees the VLM's free description (findings 2026-11-01 note). Each is developed and compared on **dev** only.

**Why a dev / test split now.** Phase 2 will try several methods. If they are chosen on the same images they are scored
on, the final number is optimistic. **The split is by dataset (user decision 2026-11-08):**
- **dev**: D1, D2, D3 (v1/v2, already analysed repeatedly), N1 (colorectal adenoma), N4 (lung). Phase 1 runs on all of
  their images; phase 2 is developed on them.
- **test**: N5 (colorectal adenocarcinoma grade), N6 (breast IDC grade). No model is called on them, and their images
  are not looked at, until phase 2's methods are fixed. Then they are run **once**, on B and at most 2 methods fixed in
  advance, and those are the numbers reported.

A dataset-level split keeps every dev dataset whole (no halved samples) and makes the test a transfer to unseen organs
and tasks, which is stricter than a held-out half of the same patients. Its costs: the survey table has no breast
number until the end, and both test datasets are 3-class grading tasks.

## 2. Data

General rules: no image used by an earlier run of this project; split and sample by patient (or specimen) with seed
20261108; purity check by eye on 8 images per class before any model call, filters logged; option position balanced as
in v1 §3. All archives are in `[path redacted]` (downloaded 2026-11-08 unless noted). No
model has been called on any of them.

**Dev / test split.** By dataset, §1. Within a dataset, up to 40 images per class, round-robin across patients
(slides, specimens). N5 and N6 are prepared only when phase 2 is fixed; their prep rules below are fixed now.

| id | organ / task | classes | clusters (all) | source, license |
|---|---|---|---|---|
| D1–D3 (dev) | v2 reference: colorectal (UniToPatho test), prostate (SICAPv2 test, SICAPv2 Train slides) | as v2 | as v2 | already run |
| N1 (dev) | colorectal adenoma, type × dysplasia grade | TA-LG, TA-HG, TVA-LG, TVA-HG | slides: 82 / 17 / 28 / 13 (UniToPatho `train_wsi.txt`) | local; pilot ROIs excluded |
| N4 (dev) | lung carcinoma, type × differentiation | aca_bd, aca_pd, scc_bd, scc_pd | patients: 10 / 11 / 10 / 8 | figshare 25459174, CC BY 4.0 |
| N5 (test) | colorectal adenocarcinoma, WHO grade | G1, G2, G3 | specimens: 99 / 74 / 23 | Mendeley yfp5sfj47m v4, CC BY-NC-ND 4.0 |
| N6 (test) | breast IDC, Nottingham grade | G1, G2, G3 | specimens: 33 / 39 / 43 | Mendeley w7jjcx7gj6 v2, CC BY-NC-ND 4.0 |

Per-dataset notes:

- **N1** as the 11-06 draft §2 (block selection as v1). Prepared 2026-11-08 (`data/confirm_v3/n1/`): 160 images, 91
  slide clusters (TA-LG 40, TA-HG 15, TVA-LG 26, TVA-HG 10), 0 slides shared with D1, pilot ROIs excluded.
  **HG label noise.** The contact sheets show HG blocks that look like normal crypts or stroma (lay judgement; neither
  the user nor Claude is a pathologist): the HG label covers a 7 mm ROI and the focus may be small. A label-blind
  alternative rule (most hematoxylin-dense block among blocks with tissue ≥ 0.5) was tried before any model call and
  **not adopted**: on 16 HG ROIs it fixed the stroma block but not the normal-crypt ones (about 4/16 doubtful under either
  rule); kept in `data/confirm_v3/n1_hemrule_rejected/`. UniToPatho has no finer labels. So N1's HG classes carry
  ROI-level label noise, which lowers every arm's accuracy and shrinks gaps; reported as a limitation. Per-class B
  accuracy is reported so that an unusable class is visible.
- **N4** (LungHist700, Diosdado et al., Sci Data 2024). `data/data.csv` gives the patient ID of every image. Images
  1200 × 1600, 20× or 40×. Classes `md` and `nor` not used (a 2 × 2 like N1; the pipeline runs on any class count, but
  6 classes would give 15 pairs). Per side and class, half 20× and half 40×, so magnification cannot carry the label.
  No crop: long side resized to 1024. 8–11 patients per class, so CIs will be wide.
  Prepared 2026-11-08 (`scripts/v3_prep.py n4`, `data/confirm_v3/n4/`): 160 images, 32 patient clusters
  (aca_bd 10, aca_pd 11, scc_bd 10, scc_pd 8). Note from a first look at the contact sheets (not a pathologist's check):
  staining intensity varies strongly between images (pale lilac to saturated pink), probably by patient or batch;
  with few patients per class, stain could be partly confounded with class.
- **N5** (CRC-HGD v1, Isfahan). File name `[Sample]_CRC_[Grade]_[Archive]_[Mag]_[Index]`; one cluster = one sample.
  Images 800 × 800 at 4×/10×/20×/40×. 10× images: G1 245, G2 210, G3 97. **Recommended 10×** (WHO grade = share of
  gland formation, visible at low power; 4× has one image per sample and is far from the scales Patho-R1 was trained
  on) [open]. The 8 normal and 7 mixed images are not used. G3 has 23 samples.
- **N6** (Databiox, Bolhasani et al. 2020). Same file naming (`[Sample]_BC_[Grade]_[Archive]_[Mag]_[Index]`).
  Specimen counts from the archives are 33 / 39 / 43 = 115, not the 124 the record states. **Recommended 20×**
  (Nottingham grade combines tubules, nuclear pleomorphism and mitoses; 20× is a compromise) [open]. Image counts at 20×:
  43 / 61 / 48, so 40 per class is possible.
- Contamination: unknown for all. Patho-R1's training corpus (arXiv 2505.11404, Appendix A) is to be checked [CHECK].

## 3. Models and arms

Perceiver Patho-R1-7B. Reader and decide model Qwen3-4B, thinking off, greedy. Prompts as v2, verbatim.

- **B** (baseline): question-aware perception, PathAgent mode B; **B-direct**: the VLM's own answer, from the same calls.
- **A**: free description.
- **FX-L**: one fixed set per dataset, ≤ 6 questions, written by Qwen3-4B with v1's `QUERY_WRITER` from the full class
  list, greedy, written once, checked against the DX lexicon, shown to the user, frozen read-only (sha printed by every job).
- Versions per image as v1 §3 (each truth-containing ordered pair, plus the removed pair); swap and blank as v1.

**Frozen FX-L sets** (SLURM 1237283, Qwen3-4B greedy; written once, `data/confirm_v3/fx_sets.json`):

| # | N1 colorectal adenoma | N4 lung carcinoma |
|---|---|---|
| 1 | What is the architecture of the lesion? | What is the predominant cell type and its differentiation level? **[DX: "differentiat"]** |
| 2 | What is the pattern of cell arrangement? | What is the architecture of the lesion and how does it compare to normal lung tissue? |
| 3 | What is the degree of nuclear atypia observed? | Are there any signs of necrosis or pleomorphism in the cells? |
| 4 | Are there any areas of crypt distortion or elongation? | Is there evidence of invasion into surrounding structures? |
| 5 | Is there evidence of vascular invasion? | What is the presence and pattern of nuclear atypia? |
| 6 | What is the presence and appearance of glandular structures? | Are there any characteristic cytoplasmic features or staining patterns? |

No question names an option or carries an option letter. **N4 Q1** asks for the differentiation level, which is N4's
grade axis itself, and "cell type" is close to its type axis (adenocarcinoma vs squamous). It cannot carry the offered
options (the set is the same for every image), but it invites the VLM to state the grade directly. **Kept as written
(user decision 2026-11-08):** phase 1 measures the method as it is, and a hand edit would put a human writer into the
AI-written arm. Consequence, stated in advance: N4's FX-L may look better on scale (grade) pairs than a set that asks
only morphology would. Also noted: N1's set does not ask about villous architecture, the feature that separates TA from
TVA; this is reported, not fixed (phase 2 material).

## 4. Outcomes (all descriptive)

Per dataset × arm, on the dev datasets, patient- (slide-, specimen-) cluster bootstrap, 10,000 resamples, seed 20261108.

- **Primary:** decision accuracy (v2 rule: mean P(truth) over both orders > 0.5), and the gaps **FX-L − B** and
  **A − B** with 95% CIs.
- Secondary: B-direct accuracy; threshold-free pair AUC (findings §6) for FX-L − B; the same gaps split by pair type
  (scale / category, N1 and N4 only; N5 and N6 have scale pairs only); accuracy by truth direction (tilts); F18 verdict
  rate (share of FX answers naming a diagnosis); blank-image screen.
- Pipeline check, not an outcome: FX option pull must be 0 (|pull| < 0.005, else stop).
- **Informativeness:** a dataset with B accuracy < 0.65 is flagged uninformative; its gaps are still reported, marked so.
- The survey table puts D1–D3 (v2 numbers) and N1, N4–N6 side by side.

## 5. Lexicons (fixed before any reader call)

- N1 and N4 as the 11-06 draft §7.
- N5 / N6: adenocarcinoma, carcinoma, cancer, malignan, benign, invasive ductal, IDC, grade, G1/G2/G3, well /
  moderately / poorly differentiated, bare "differentiat*", Nottingham, Elston. Kept as morphology: gland(ular), tubule,
  tubular formation, pleomorphism, mitos(is/es), mitotic, nucleoli, necrosis.
- Tests as `scripts/test_strip_dx.py` / `test_mask_dx.py`, mutation-checked, residual audit before any reader call.

## 6. Procedure

1. Prep (CPU), dev datasets only: manifests, contact sheets of 8 images per class for the purity check
   (`scripts/v3_prep.py`; N4 done 2026-11-08).
2. FX-L sets and lexicons with tests; show the sets to the user; freeze this file under a dated name.
   Status 2026-11-08: lexicons in `scripts/v3_tasks.py`, tests `scripts/test_v3_dx.py` (all pass, every term
   mutation-checked; "adenomatous", "villous adenoma", "adenocarcinoma" dropped as redundant substrings). FX-L writer
   `scripts/v3_write_fx.py` submitted (SLURM 1237242).
3. Analysis code before data: `scripts/v3_analyse.py`, validated by reproducing v2 D3 numbers.
   Status 2026-11-08: `--validate` reproduces v2 D3 and D2 × Patho-R1 exactly (accuracy B / FX-L / B-direct, FX-L − B,
   pair-type differences, pair-AUC differences, seed 20261023), and B relabelled as FX-L gives a gap of 0.
   Runner `scripts/v3_run.py` = `v2_run.py` + 4 listed changes; regression: its decide stage on the v2 smoke d3 records
   reproduces `results/v2_smoke_20261027T053622Z/d3/decisions_patho-r1-7b.jsonl` byte for byte.
4. Smoke: 4 images per class per dataset, defects only.
5. User approval, then the dev run (A100 pinned): B first, then A and FX-L. Results in `results/v3_<UTC>/`.
6. Survey report; findings and EXPERIMENTS updated. N5 / N6 stay unprepared and unused.

Engineering: add task configs (question, options, DX lexicon) to the runner; old tasks must reproduce bit-for-bit
(v2 smoke records as regression test). The runner already handles any class count (`versions`, `confirm_run.py:60`).

## 7. Known limitations

- One VLM, one reader, one FX-L set per dataset (phase 1 numbers depend on that set's wording, F12).
- Mostly grading tasks; category-type pairs only in D1, N1, N4.
- Small cluster counts (N4 8–11 patients per class; N5 G3 23 samples), so wide CIs.
- The test datasets are both 3-class grading tasks, so phase 2's test says nothing about category-type tasks.
- Patches chosen in advance and a pairwise choice, not PathAgent's slide navigation over a full differential.
- Contamination unknown.

## 8. Cost

Per dataset (≈ 120–160 images), Patho-R1 ≈ 1.5–2.5 GPU-h plus ≈ 0.5–1 GPU-h for reader and decide. Four new
datasets ≈ 10–14 GPU-h on A100 in total; phase 1 runs only N1 and N4 (≈ 5–7 GPU-h).

## 9. Deferred to phase 2

Calibration of the fixed-set tilt, rewritten or multiple sub-question sets, the option-blind image-adaptive writer, a
second VLM if one becomes informative. Each needs its own pre-registration, developed on dev, scored on test once.

## 10. Deviations

(none; draft)

### Notes (not deviations)

- 2026-11-08 smoke `results/v3_smoke_20261108T102911Z` (jobs 1237301–04, A100, 4 images/class): defects only, no accuracy
  computed. 0 crashes, 0 hit_max_tokens, 0 empty outputs, 6/6 FX answers per image, 0 missing evidence, FX and A option
  pull = 0 (real and blank). Decide mass < 0.5 on real images: N1 A 9/128; N4 A 30/128, FX-L 21/128 (v2: A ~12%, FX-L
  ~1%). Inspected: the evidence names neither choice (Patho-R1 calls the lesion benign papilloma, angiosarcoma, etc.) and
  the reasoner puts mass on an unlisted letter. This is perceiver content, not a pipeline defect; reported as is.
- Residual-strip audit (§5): lexicons unchanged. Surviving diagnostic words name no class of that dataset (N1: benign,
  malignan*, carcinoma, hyperplastic polyp, serrated; N4: benign, papilloma, sarcoma). The decision uses the raw
  evidence; the strip feeds only the reader measure. 10 real smoke sentences added to `scripts/test_v3_dx.py` (all pass).
- 2026-11-09 full dev run done (`results/v3_20261109T003159Z`, jobs 1238482–85, all COMPLETED on A100, 0 missing
  evidence, script sha dc0b48e7ce4981e5, fx_sets ccc97475803d4885 / v3 8ae37aa300ac21bb). `scripts/v3_analyse.py` run
  unchanged: N4 informative (B 0.821; FX-L − B −0.092 [−0.151, −0.036]), N1 uninformative (B 0.556). Findings F23;
  follow-up exploratory checks F24 (low decide mass) and F25 (FX-L × A complementarity).
