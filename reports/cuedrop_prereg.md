# Cue dropout: what counts as success (written 2026-11-18, before any cue-dropout result was seen)

**Motivation.** The cue × context swap (reports/mech_swap.md) showed two things:
- Fine-tuned M leans on the marked cue phrases. Deleting the cues costs it 9–10 ranking points; the frozen probes lose 4–7.
- The dialect ranking gap is largest when risk is carried outside the cue phrases. With cues deleted, the frozen Standard probe's gap is +7.1, against +4.6 with cues.

**Intervention.** `<system>_cd50`: each epoch, each Standard training message has all its marked cues deleted with probability 0.5.
- Everything else is identical to the plain recipe: items, labels, epochs, steps, shuffle order and LoRA init.
- Only the training texts differ, so each comparison is paired by construction.

**Runs.** Same 5 folds by triplet, seed 2027.

| Comparison | Models | Isolates |
|---|---|---|
| `mlora_cd50` vs `mlora` | Qwen3-1.7B, gemma-2-2b-it, Llama-3.2-3B-Instruct | cue dropout alone |
| `vthenm_cd50` vs `vthenm` | same 3 models | cue dropout on top of D |

## Primary outcome (natural texts: regular test items)

**Dialect ranking gap.** Definition:
- triplet pair accuracy on Standard, minus the mean over the 5 dialects;
- riskiness = score(high) − score(low).

**Test.** Gap of the plain system minus gap of `_cd50`, with a paired bootstrap over triplets: per model, and pooled as the mean of the 3 models.

**Success.** Both of the following:
- the pooled gap reduction's 95% CI excludes 0;
- Standard risk-tier macro-F1 drops by no more than 2 points, pooled.

## Secondary outcomes

- Dialect risk-tier macro-F1 and dialect high-risk recall, paired difference.
- On the swap set:
  - context-only gap S0−D0;
  - cue dependence on dialect, DD−D0;
  - the cue and context contrasts DS−DD and SD−DD.

**Mechanism check.** If cue dropout works through the hypothesised route, it should shrink S0−D0 and DD−D0 more than DS−DD.

## Prediction, stated in advance (uncertain)

The frozen probe already reads context more than M, yet its context-only dialect gap is larger (+7.1 vs M's +4.5). So reading Standard context better need not transfer to dialect context.

Expectation:
- `mlora_cd50` alone may reduce cue dependence without closing the dialect gap;
- `vthenm_cd50` is the arm more likely to help, because D already reduced M's cue dependence.

A null result is reported as a null.

---

# Natural-text check: explicit vs hinted seeds (written 2026-11-18, before looking at any result split by cue_type)

**Data.** The clinician seeds carry `cue_type` = explicit (101) or hinted (100), balanced across risk tiers (about 33 per tier in each group).

**Claim from the swap.** For Standard-trained readers, the dialect penalty is largest when risk is carried outside explicit cue phrases. On natural texts, the claim predicts a larger dialect gap on hinted items than on explicit ones.

**Measure.** For each cue type:
- dialect gap in risk-tier macro-F1 (Standard − mean over the 5 dialects);
- dialect gap in high-risk recall.

**Contrast.** Difference-in-differences, DiD = gap(hinted) − gap(explicit). Paired bootstrap over triplets, pooled as the mean over models.

**Readers.** Existing predictions only:
- M (`mlora`) on all 14 models;
- D→M on the 3 models that have it;
- frozen probes `std` and `dia` (pmean, base, picked layer) on 14 models.

**Prediction.**
- DiD > 0 for M and for the Standard-trained probe.
- DiD ≈ 0 for the dialect-trained probe. This is a partial control: hinted items may simply be more fragile under any shift, and a near-zero DiD here argues against that.

**Secondary.** Triplet pair accuracy split by pair class: both members explicit (34 pairs per variety) vs both hinted (33). Small n, so descriptive only.

**Limitation.** Hinted items may sit closer to the tier boundaries in Standard as well, so a positive DiD for Standard-trained readers could partly reflect fragility rather than dialect-specific misreading. The dialect-trained probe and the Standard-side F1 per cue type are reported alongside to judge this.

**Deviations noted before running (2026-11-18).**
- The saved `dia` probe scores have no Standard items, so its gap cannot be computed from the files. The script refits the `dia` probe from the cached features (same Ridge, folds and layer), scores all items, and checks that its dialect scores match the saved ones.
- D→M is included for every model that has complete predictions, not only 3.
- Added control, holding the texts fixed: on the same dialect items, the misread penalty = F1(`dia` probe) − F1(`std` probe), per cue type. DiD > 0 here means the Standard-trained reader loses more on hinted dialect items than a reader that can read dialect does.

---

# Addendum: hinted-gap outcome for cue dropout (written 2026-11-18, after the cue-type result, before any cue-dropout metric)

The cue-type check (reports/mech_cuetype.md) found:
- the dialect gap is larger on hinted seeds for fine-tuned M and D→M;
- this survives label-free calibration (M +3.7, D→M +3.3 F1 DiD);
- for the frozen probe the excess is mostly calibration.

Only cue-dropout training losses and file counts had been looked at when this was written.

**Added secondary outcome.** Paired Δ = cue dropout − plain in:
- the hinted DiD (F1 and high-risk recall, raw and calibrated);
- dialect high-risk recall on hinted items.

The test uses the same triplet resamples, via `python -m src.mech.cuetype --systems mlora,vthenm,mlora_cd50,vthenm_cd50`.

**Expectation.** If cue dropout works through the cue-shortcut route, it shrinks the hinted DiD (Δ < 0) and raises hinted dialect recall.

---

**Deviation note (2026-12-17, before any cue-dropout verdict).**
- The Windows run was killed twice. Only `mlora_cd50` on Qwen3-1.7B finished, and no comparison was computed.
- The rerun on the BRAC DGX Spark trains both cue-dropout variants on all 14 models.
- **The pre-registered verdict stays as written:** pooled over the 3 Stage-0 models, in `reports/mech_cuedrop.md`.
- The 14-model result is reported separately as an extension, in `reports/mech_cuedrop_all14.md`.
- Results come from a different machine than the earlier silver results. bf16 training is not bit-reproducible: a same-seed rerun reproduced 89% of predictions.
