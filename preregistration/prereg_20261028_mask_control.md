# Strip control: term masking instead of sentence deletion (2026-10-28)

**Status: written 2026-10-28, before any masked-reader output exists.** The user asked for this control
on 2026-10-28. It is a follow-up to an **exploratory** finding (`docs/findings_20261027.md` F17, §3.1, §3.4),
so its result stays exploratory. Writing the rules down first only stops them from being bent after the
fact. Deviations go in §6.

## 1. Question

In v2 the evidence reader sees **stripped** evidence: `confirm_run.strip_dx` deletes every sentence that
names a diagnosis or refers to an option letter. On D3 × Patho-R1:

- Arm B: decision accuracy 0.735, trail accuracy 0.569, gap **+0.167 [0.104, 0.233]**.
- FX-L: gap +0.027.

But the strip deletes about 70% of B's text (raw median 837 → 244 characters), including morphology that sits
in the same sentence as a diagnosis name.

**Question: is B's gap a property of B's evidence, or an artefact of sentence-level deletion?**

## 2. Intervention

`scripts/mask_dx.py` → `mask_dx`. It uses the same DX lexicon and the same `OPTION_LETTER` rule as `strip_dx`,
and removes `<answer>` and think tags as `strip_dx` does. But it **keeps every sentence** and replaces only:

- the words that contain a DX term → `[diagnosis]`;
- option-letter references → `[option]`;
- grading expressions ("3+4=7", "score 7", "grade group 2") → `[grade]`. `strip_dx` removed these with
  their sentence; masking alone would leave them as a grade leak.

Tests: `scripts/test_mask_dx.py`. It covers the 15 leak and 7 keep cases of `test_strip_dx` and 9 real-text
cases, and mutation-checks the residual audit.

**Everything else is unchanged:**
- the same reader prompt (`confirm_run.READER`), model (Qwen3-4B, thinking off, first-token probabilities,
  forward and reversed class order);
- the same records (every real-image record of `results/v2_20261027T152026Z/*/decisions_*.jsonl`);
- the same evidence assembly. The runner rebuilds each record's raw evidence and **asserts**
  `len(strip_dx(raw)) == stripped_chars`, i.e. that the v2 evidence is reproduced exactly;
- the decide step is not re-run. Decision accuracy is v2's.

## 3. Known limitation, stated in advance

Masking keeps sentences in which B compares the options, such as "[diagnosis] ([option]) would show discrete,
well-formed glands". These describe an option's definition, not the image. So:

- **masked-trail accuracy is an upper bound** on what B's findings carry;
- **stripped-trail accuracy is a lower bound.**

The two bracket the quantity of interest.

## 4. Procedure

1. **Audit (CPU), before any reader call.** Mask every evidence item. Count residual DX terms, option letters,
   class abbreviations and grade expressions per arm and cell. Write 20 masked B texts for reading.
   Stop if any DX term or option letter survives.
2. **Smoke:** D3 × Patho-R1, 2 images per class, defects only (parse, mass, crash). No outcome is looked at.
3. **Full:** all 6 cells, real-image records only. Output goes to `results/mask_<UTC>/`, a new directory; v2
   files are not touched.
4. **Analysis:** `scripts/explore_v2_trail.py` logic, with masked implied distributions. Report, for every
   cell and arm, decision, stripped trail, masked trail, gap_mask = decision − masked trail, and FX-L − B in
   masked trail, all with slide-cluster CIs. Also report reader mass on masked evidence.

## 5. Interpretation rules (fixed now)

Primary cell: D3 × Patho-R1. Secondary: D2 × Patho-R1.

- **"B's decision is not carried by its conclusion-free trail" (F17) is upheld** in a cell only if B's
  gap_mask has a lower 95% bound > 0 **and** B's gap_mask − FX-L's gap_mask has a lower bound > 0. Because
  the masked trail is an upper bound (§3), a gap that survives masking is the conservative result.
- **F17 is withdrawn for that cell** if B's gap_mask CI contains 0. In that case the stripped gap came from
  deleting morphology together with diagnosis names. The finding is then about the strip, not about B.
- Anything in between, e.g. the gap shrinks but stays positive while the B − FX-L contrast loses its bound,
  is reported as "reduced, not resolved", with both numbers.
- Whichever outcome, the result is recorded in `docs/findings_20261027.md` (F17) and `docs/EXPERIMENTS.md`.
- No change to masking rules after outputs are seen, except to fix a leak found by the audit. Any such fix
  is logged in §6.

## 6. Deviations

All three were found by the §4 step 1 audit, **before any reader call**. Each fixes a leak under §2's own rule
("grading expressions that `strip_dx` removed with their sentence"). The interpretation rules (§5) are
unchanged.

1. **Grade adjectives** (audit `results/mask_20261028T042359Z`). "higher-grade patterns", "lower-grade",
   "high-grade prostatic …" survived masking: 289 occurrences in B text on D3 × Patho-R1 that the strip had
   deleted. They name the grade level directly. Now `\b(\w+[- ])?grade[sd]?\b` → `[grade]`.
   - Side effect: this also masks "high-grade" in sentences that `strip_dx` kept, e.g. "high-grade nuclear
     features". Masked text is therefore not a strict superset of stripped text for these words.
   - The audit also counted the `[grade]` placeholder itself as a residual. Fixed.
2. **"Gleason N", ranges, parenthesised numbers** (found by reading `results/mask_20261028T042609Z/audit_B_examples.md`,
   then a digit scan of all masked prostate text).
   - "lower-grade adenocarcinoma (Gleason 3)" gave "([diagnosis] 3)". "Gleason pattern 4 or 5" gave
     "[diagnosis] or 5". Also "patterns 3/4", "gland pattern (4)", "[grade] pattern (5)".
   - Now a `GLEASON` rule (→ `[diagnosis]`) and a `PAREN_NUM` rule. The residual audit was extended to
     each of these forms, with mutation tests.
3. **Final audit:** `results/mask_20261028T043259Z`.
   - `mask_dx.py` sha `4e549a82e31ab02a`; residuals none in all 6 cells; every record's raw evidence was
     reproduced (`len(strip_dx(raw)) == stripped_chars`).
   - Left unmasked by design: about 9 long-distance digit references in Patho-R1 prostate text across D2 and
     D3 unique texts, e.g. "(well-formed glands) and 5 (sheets of cells)", "the 3 component". Rare, so
     not chased.

## 7. Result (2026-10-28)

Run: `results/mask_20261028T043259Z` (SLURM 1194248, A100; smoke `results/mask_smoke_20261028T043426Z`,
job 1194247, 0 defects). All 6 cells complete (20,608 records); reader mass on masked evidence ≥ 0.85
everywhere except D1 A / FL / FX-G (24 / 6 / 24 records), as in the stripped run. Analysis:
`scripts/mask_analyse.py` (validated before the run: with masked := stripped implied it reproduces
`explore_v2_trail` exactly) → `analysis.json`, `analysis_stdout.txt`.

| cell | B gap strip | **B gap mask** | FX-L gap mask | B − FX-L gap mask | FX-L − B trail mask | §5 verdict |
|---|---|---|---|---|---|---|
| **D3 × Patho-R1** (primary) | +0.167 [0.104, 0.233] | **+0.113 [0.069, 0.161]** | +0.036 [−0.042, 0.105] | +0.077 [−0.012, 0.175] | −0.015 [−0.079, 0.053] | **reduced, not resolved** |
| D2 × Patho-R1 (secondary) | +0.104 [0.024, 0.191] | **+0.077 [0.018, 0.141]** | +0.045 [−0.040, 0.120] | +0.033 [−0.051, 0.122] | −0.039 [−0.115, 0.034] | reduced, not resolved |
| D1 × Patho-R1 | +0.024 | −0.006 [−0.055, 0.040] | −0.015 | +0.009 | −0.009 | withdrawn |
| D3 × 72B (uninformative) | +0.051 | −0.012 | −0.009 | −0.003 | +0.009 | withdrawn |
| D2 × 72B (uninformative) | −0.018 | +0.012 | −0.042 | +0.054 | +0.036 | withdrawn |
| D1 × 72B (uninformative) | −0.036 | −0.036 | +0.048 | −0.083 | −0.125 [−0.241, −0.012] | withdrawn |

Trail accuracy, D3 × Patho-R1 (decision / stripped / masked): B 0.735 / 0.569 / **0.622**;
FX-L 0.643 / 0.616 / 0.607; A 0.548 / 0.542 / 0.518; FX-G 0.559 / 0.530 / 0.536.

Reading, by the §5 rules:
1. Sentence deletion explained about a third of B's gap on prostate (D3 0.167 → 0.113; D2 0.104 → 0.077).
   What remains is still above 0 in both Patho-R1 prostate cells, against a masked trail that is an upper
   bound (§3).
2. The contrast with FX-L does not reach its bound in either cell, so the pre-specified claim is
   **"reduced, not resolved"**, not "upheld".
3. With masking, B's trail and FX-L's trail carry the same amount (D3 −0.015 [−0.079, 0.053]). The earlier
   exploratory statement that FX-L's trail carries "at least as much, possibly more" than B's was partly
   the strip; "about the same" is what survives.
4. On colorectal (D1) and in every 72B cell there is no gap to explain.
