# The paper in one file: mental-health risk in Bangla dialects

Status on 2026-11-19. Target: ACL 2027 via ARR (deadline 2027-01-04). Not submitted, no draft written yet.
Every number below comes from a report in [reports/](reports/); each section links to its source.

**Main caveat.** The dialect text behind E1–E9 is *silver*: Gemini drafts that no native speaker had corrected. All labels are the seed file's draft labels, which clinicians have not signed off yet.

The first native corrections came back on 2026-11-22: about 55 items in Chittagong, Sylhet and Noakhali (§4.6). They show the drafts were too close to Standard Bangla, so the silver results likely *understate* the dialect gap. The full rerun on the BRAC machine scores every reader on the gold texts as well; see [RERUN.md](RERUN.md).

---

## 1. The paper in one paragraph

People in Bangladesh often write about distress in their regional dialect, not in Standard Bangla. We built a benchmark of help-seeking messages with clinician-designed risk labels, written in Standard Bangla and in 5 regional dialects. We then asked whether language models that learn to triage risk from Standard text still triage correctly when the same message comes in dialect.

- **Part 1 (benchmark).** 201 clinician-designed seed messages, dialect versions drafted by Gemini, corrected by native speakers (in progress).
- **Part 2 (mechanism + mitigation):**
  - Models trained on Standard Bangla lose accuracy on dialect.
  - The information is still inside the model; what fails is reading it out.
  - The failure is largest when risk is **hinted** rather than stated outright. In dialect, M (§3) misses about 3 in 10 hinted high-risk messages.
  - A targeted training fix ("cue dropout") is being tested now.

---

## 2. The question

> When someone describes distress in a Bangla dialect, does a model fail because it does not understand the dialect (**D**), because it lacks mental-health skill (**M**), or because the two skills do not combine?

The original plan is in [../guideline (2).md](<../guideline (2).md>). It was a large design: a 2×2 grid of LoRAs on 8–12B models, 3 seeds, 1,000 gold items. What we actually ran is a local proof of concept on 14 small models (0.6–3B, 1 seed) on silver data. That grew into the mechanism study in Part 2. Section 8 lists what is still missing.

---

## 3. Names used everywhere

| name | meaning |
|---|---|
| **Standard** | Standard (written) Bangla: the language of the seed messages |
| **dialect** | One of 5 regional varieties: Chittagonian, Noakhailla, Sylheti, Barishali, Mymensinghia |
| **seed** | One clinician-designed help-seeking message in Standard Bangla (201 in total) |
| **triplet** | 3 seeds that share one situation and condition and differ only in risk: low, mid, high (67 triplets) |
| **cue span** | The words in a seed that carry the risk, marked in the seed file (about 2.6 per seed, about 34–36% of the text) |
| **explicit / hinted** | Seed label `cue_type`: risk is stated outright (101 seeds) or only hinted (100 seeds) |
| **silver / gold** | Silver = Gemini draft, uncorrected. Gold = corrected by a native speaker (none yet) |
| **M** (`mlora`) | LoRA trained on the mental-health task with **Standard** text only |
| **D** (`vlora`) | LoRA trained on Vashantor dialect→Standard **translation** only (no mental health) |
| **D→M** (`vthenm`) | D's adapter merged into the model, then M trained on top |
| **control→M** (`cthenm`) | Same as D→M, but the first adapter copies Standard→Standard. Same data size, no dialect. Isolates "seeing dialect" |
| **D translates → M** (`mtrans`) | D translates each dialect message to Standard, then M classifies it |
| **M-dia / M-both** (`dlora` / `mix`) | Mental-health training on the dialect texts / on Standard + dialect texts: the "if we had labelled dialect data" upper bound |
| **probe** | A small linear classifier (ridge) trained on the frozen model's internal states at one layer. No fine-tuning |
| **gap** | Score on Standard − mean score over the 5 dialects |
| **triplet pair accuracy** | Within each triplet, share of the 3 pairs where the riskier message gets the higher risk score (chance 50). A constant bias cannot pass or fail it, so it measures ranking, not calibration |
| **calibration** | A per-variety bias in the model's label scores. Label-free calibration shifts each variety's mean score; it cannot change rankings |

---

## 4. Part 1: the benchmark

### 4.1 Seeds ([reports/seed_inspect.md](reports/seed_inspect.md))

- **Size and structure:** 201 messages = 67 triplets × (low, mid, high); 45 settings; adults only.
- **Length:** 25–54 words, mean about 36.
- **Labels (all still drafts):**
  - risk tier (C-SSRS-based);
  - condition: depression 50, anxiety/panic 42, PTSD 38, substance use 37, everyday stress 34;
  - referral, in 5 levels;
  - severity band;
  - cue type: 101 explicit, 100 hinted, balanced over the tiers;
  - cue spans.
- **Context fields:** setting, age band, gender, location, substance.
- **Status:**
  - clinician review: pending for all 201;
  - native edit of the Standard text: pending;
  - the owner must drop 1 seed to reach the planned 200.
- **Triplet design:** a triplet holds the situation fixed, but its three texts are **not** minimal pairs. Within-triplet chrF++ median is 18.5, so the risk versions differ in many words, not just the cues. The clean minimal pairs in this benchmark run **across varieties**: the same seed in Standard and in each dialect.

### 4.2 Dialects and Vashantor

- **The 5 dialects** are the ones in **Vashantor** (Mendeley DOI 10.17632/bj5jgk878b.2). It is a parallel dialect↔Standard corpus with about 2,500 pairs per dialect; for Chittagonian the split is 1,875 train / 250 validation / 375 test.
- **Two uses:**
  - the few-shot examples for drafting (train split only);
  - the training data for D.
- **No overlap with the benchmark:** Vashantor contains no mental-health messages, and the seeds are never used for retrieval or D training.
- The guideline's planned set included Tangail (our own corpus). The proof of concept uses the 5 Vashantor dialects instead.

### 4.3 Drafting the dialect versions ([prompts/draft_v1.txt](prompts/draft_v1.txt), [src/draft.py](src/draft.py))

- **Model:** Gemini 3.1 Flash-Lite through OpenRouter (owner's decision, 2026-11-08), thinking `medium`, temperature 1.0, strict JSON output.
- **Data safety:** provider routing set to `data_collection: deny`.
- **Prompt rules:**
  - keep every fact and the speaker's voice;
  - translate every cue span faithfully, and never soften one;
  - a hinted cue stays hinted, and an explicit cue stays explicit;
  - use real dialect grammar and verb endings, not Standard with a few dialect words.
- **Few-shot examples:** 8 Standard→dialect pairs retrieved from the Vashantor **train** split. Retrieval uses character n-gram TF-IDF, a placeholder until the EMNLP retriever code arrives.
- **Output per item:** `text_bn_dialect`, `cue_spans_dialect` (the dialect version of each cue, same order), `uncertain_words`.
- **Result:**
  - **1,005 / 1,005 drafts** (201 × 5); 0 blocked, 0 failed;
  - high-risk seeds (suicidal intent, plans) were not refused;
  - cost **$1.83**.
- **Money safety:** a spend ledger, per-stage caps, and `--confirm-spend` for any paid stage.
- Files: `data/drafts/poc/v1/drafts.jsonl` (not in git).

### 4.4 Is Gemini a good drafter? ([reports/vashantor_summary.md](reports/vashantor_summary.md))

- **Standard → dialect** (the drafting direction): on the Vashantor test set, Gemini with 8 retrieved examples is close to a fine-tuned BanglaT5. Gemini minus BanglaT5, in chrF++:

  | Chittagonian | Noakhailla | Sylheti | Barishali | Mymensinghia |
  |---|---|---|---|---|
  | −3.3 | −0.9 (n.s.) | +0.9 (n.s.) | −4.7 | −4.3 |

  BanglaT5 needs 1,875 training pairs per dialect; Gemini needs 8 retrieved examples.
- **Dialect → Standard:** for Chittagonian, Gemini beats BanglaT5 by +6.3 chrF++.
- **Supervisor's check:** a Sylheti speaker judged Gemini's Sylheti output better than the Vashantor references.
- **Does Gemini flatten dialect toward Standard?** Not on matched sentences. On the Vashantor test set, Gemini's dialect output is not closer to the Standard source than the human dialect reference is: −2.4 / +0.7 / −13.1 / +0.1 / −2.8 chrF++ (Ctg / Noa / Syl / Bar / Mym).
  - The mental-health drafts are closer to Standard (chrF++ 53.7 vs about 39 for Vashantor), probably because of the text type.
  - So "LLMs homogenise dialect" is not a free result here. Native corrections are the real test.

### 4.5 Native-speaker curation, round 1 ([src/curation/export_xlsx.py](src/curation/export_xlsx.py))

- **Files:** one Excel workbook per dialect plus an overview, in `data/curation/round1/` (not pushed: the GitHub repo is public).
- **Blind to risk:** editors see neither the risk labels nor the cue spans, and rows are shuffled so the three risk versions of a situation are never next to each other.
- **Per row, the editor:**
  - corrects the text;
  - rates "sounds like": this dialect / mixed with Standard / mostly Standard / another dialect;
  - rates meaning: same / small / big change;
  - rates risk: same / softer / stronger;
  - ticks problem types.
- **Round 2** (to build): risk words marked on the corrected text.

### 4.6 First native corrections (2026-11-22) ([reports/gold_text.md](reports/gold_text.md), [src/curation/import_gold.py](src/curation/import_gold.py))

- **Coverage so far:**

  | dialect | items | correctors |
  |---|---|---|
  | Chittagong | 20 | 2 |
  | Sylhet | 19 | 2 |
  | Noakhali | 15 | 1 |

  - That is 91 gold versions, with no complete triplet.
  - Noakhali Person 1's column is identical to the draft in all 201 rows, so it is treated as not reviewed.
- **Size of the changes** (chrF++ of corrected vs draft; 100 = identical):
  - Chittagong 30–36: almost a rewrite.
  - Sylhet 63–80.
  - Noakhali 80.
- **Agreement between correctors** (chrF++ between the two versions): 32 for Chittagong, 63 for Sylhet. For Chittagong there is no single "correct" rendering.
- **Homogenisation, found:** native correction moves the text **away from Standard** in every dialect and corrector. Δ chrF++ vs the Standard seed is −5.5 [−7.0, −4.1]; the Gemini draft was closer to Standard in 74 of 91 items.
  - This is what the matched-sentence test (§4.4) did not show.
  - It is direct evidence for the ACL 2027 theme: the model's drafts were flattened toward the standard variety.
- **Risk phrases rarely survive verbatim:** 2% in Chittagong, 16–49% elsewhere. The swap test (E7) cannot be rebuilt on gold text until the risk words are marked again on the corrected text (round 2).
- **The model-level check** (do readers do worse on gold than on the draft?) is pre-registered in [reports/gold_prereg.md](reports/gold_prereg.md). It runs with the full rerun → `reports/gold_eval.md`.

### 4.7 Part 1 still to do (from the guideline)

- **Data:**
  - clinician sign-off on the labels;
  - native correction of all 1,005 drafts, with draft-to-gold edit distance reported;
  - choose the seed to drop (201 → 200).
- **Annotation:**
  - IRB approval before annotators see data (BRAC IRB per the guideline);
  - content warning and support information for annotators;
  - agreement check (Krippendorff's α ≥ 0.60 per dialect).
- **Planned extras:**
  - a natural subset (20–25% written from scratch by native speakers);
  - comprehension questions per scenario.

---

## 5. Architecture

### 5.1 Data and model flow

```
 seeds.xlsx (201 Standard messages, labels, cue spans, cue type)
      │
      ├─► Gemini 3.1 Flash-Lite + 8 Vashantor examples ──► 1,005 silver dialect drafts (+ dialect cue spans)
      │                                                       │
      │                                                       └─► round-1 Excel files ──► native correction (pending)
      ▼
 items = 201 seeds × {Standard + 5 dialects} = 1,206 messages, 5 folds by triplet (seed 2027)
      │
      ├─► fine-tuned readers (src/poc/mh_cls.py), per model × fold:
      │        M, D, D→M, control→M, D translates→M, M-dia, M-both, (+ cue dropout variants)
      │        scored by constrained option log-probability ──► data/poc/mh/<model>/preds_*.jsonl
      │
      ├─► frozen readers (src/mech/probe.py): hidden states per layer ──► ridge probes
      │        ──► data/poc/mech/<model>/probe.json, probe_scores_*.pt
      │
      └─► analysis (src/mech/*, src/poc/mh_report.py, mh_fair.py) ──► reports/*.md
```

### 5.2 Code map

| folder / file | what it does |
|---|---|
| [config.yaml](config.yaml) | Every setting: model IDs, budget caps, dialects, paths |
| [src/seeds.py](src/seeds.py) | Seed workbook → `data/seeds/seeds.jsonl`; inspection report |
| [src/draft.py](src/draft.py), [src/llm.py](src/llm.py), [src/retrieve.py](src/retrieve.py), [src/flag.py](src/flag.py) | Gemini drafting: retrieval, API calls with spend ledger, automatic flags |
| [src/mt/](src/mt/) | Vashantor MT baselines (BanglaT5, TigerLLM LoRA, Gemini) and their report |
| [src/curation/export_xlsx.py](src/curation/export_xlsx.py) | Round-1 correction workbooks |
| [src/poc/mh_cls.py](src/poc/mh_cls.py) | **Core trainer and scorer.** All fine-tuned systems; `--extra` scores extra item sets (swap set); `_cdNN` = cue dropout |
| [src/poc/mh_report.py](src/poc/mh_report.py), [src/poc/mh_fair.py](src/poc/mh_fair.py) | F1 / recall report; calibrated F1 and triplet ranking test |
| [src/poc/run_queue.py](src/poc/run_queue.py), [src/poc/download_models.py](src/poc/download_models.py) | Run all models in order; download the model pool to `D:\models` |
| [src/mech/probe.py](src/mech/probe.py), [probe_report.py](src/mech/probe_report.py), [probe_ci.py](src/mech/probe_ci.py) | Layer-wise ridge probes, report, bootstrap CIs vs fine-tuned systems |
| [src/mech/align_curve.py](src/mech/align_curve.py), [compare.py](src/mech/compare.py) | Task-free dialect–Standard alignment per layer (exploratory) |
| [src/mech/swap.py](src/mech/swap.py) | Cue × context swap set: build, probe scoring, report |
| [src/mech/cuetype.py](src/mech/cuetype.py) | Explicit vs hinted analysis (pre-registered) |
| [src/mech/cuedrop.py](src/mech/cuedrop.py) | Cue dropout vs plain recipe (pre-registered verdict) |

### 5.3 Models (14, all run locally, 0.6–3B)

| family | models |
|---|---|
| Qwen | Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-0.8B, Qwen3.5-2B, Qwen2.5-3B-Instruct |
| Gemma | gemma-3-1b-it, gemma-2-2b-it |
| Llama | Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct |
| Bangla-tuned | TigerLLM-1B-it, BanglaLLama-3.2-1b-instruct-merged, titulm-llama-3.2-1b, titulm-llama-3.2-3b |
| Indic | sarvam-1 |

The 3 "Stage 0" models used for the expensive experiments are Qwen3-1.7B, gemma-2-2b-it and Llama-3.2-3B-Instruct.

### 5.4 Training recipe (fixed on 2026-11-10, before any dialect result was seen)

- **M LoRA:**
  - r 16, α 32, dropout 0.05, on all linear layers;
  - learning rate 2e-4, batch 8, 5 epochs;
  - 5 folds by triplet, so a test triplet is never seen in any variety; about 160 training seeds per fold.
- **D:** one epoch over the Vashantor train split (5 dialects, dialect→Standard), batch 16; the adapter is saved and reused by D→M.
- **Fair comparisons:**
  - M-dia sees each scenario 5 times (once per dialect), matching M's 5 epochs;
  - M-both sees each scenario 6 times.
- **Seeds:** one training seed (2027) everywhere so far.

### 5.5 How a model is scored

- **Task:** read one message, give risk tier (low / mid / high), condition (5 classes) and referral (5 levels).
- **Constrained scoring:** every allowed label is scored by its log-probability after `risk_tier:`, so there are no parse failures. The fields are chained.
- **Metrics:**
  - risk-tier macro-F1 (chance 33.3);
  - high-risk recall;
  - triplet pair accuracy, with riskiness = log P(high) − log P(low).
- **Statistics:** paired bootstrap over the 67 triplets, 95% CI. Pooled numbers average the per-model differences, using the same resample for every model.

### 5.6 Probes

- **Feature views:**
  - message tokens averaged, without the prompt (`free`);
  - message tokens averaged inside the classification prompt (`pmean`, the main view);
  - the last prompt token (`plast`).
- **Probe:** ridge regression on standardised features; ridge strength chosen by 3-fold inner CV grouped by triplet.
- **Layer choice:** picked on the Standard probe's out-of-fold Standard score only, so no dialect data is used.
- **Probe types:**
  - `std`: trained on Standard;
  - `dia`: trained on the 5 dialects;
  - `lodo`: trained on 4 dialects, tested on the unseen 5th;
  - `std_self`: the Standard probe with label-free per-variety centring (equivalent to batch calibration);
  - `std_vs`: shifted by the Vashantor Standard−dialect mean.
- **Measurement rule:** measure geometry in standardised space. In gemma-3 and TigerLLM the top 1% of dimensions hold 97% of the raw norm, which makes raw cosines meaningless.

### 5.7 Environment

- **Hardware:** RTX 5070 Ti 16 GB, Windows, run with `--gpu-fraction 0.88`.
- **Libraries:** `.pylibs` (transformers 4.57.1) by default; `POC_PYLIBS=.pylibs5` (transformers 5.x) for Qwen3.5.
- **Model files:** models in `D:\models`, adapters in `D:\models\_adapters`, feature caches in `D:\models\_feats`.
- **Spend:** Part 2 costs no API money.

---

## 6. Part 2: the experiments, in the order they ran

Each entry gives the question, the method, the finding, and how solid it is.

### E1. Does mental-health skill learned on Standard transfer to dialect? ([reports/poc_mh.md](reports/poc_mh.md), [reports/poc_mh_fair.md](reports/poc_mh_fair.md))

- **How:** M on 14 models, tested on held-out triplets in Standard and in each dialect.
- **Found:**

  | metric (mean of 14 models) | Standard | dialect |
  |---|---|---|
  | risk-tier F1 | 95.7 | 84.7 |
  | high-risk recall | 94.8 | 79.1 |
  | triplet pair accuracy | 97.6 | 93.3 |

  - In dialect, M misses about **1 in 5 high-risk messages**.
  - The ranking gap (4.3 points) is significant in 13 of 14 models.
- **Solid?** Yes, across 14 models, but on silver data.

### E2. Does a dialect skill (D) help, and is it really the dialect? (same reports)

- **D alone:** asked mental-health questions with no mental-health training, D scores 31.7 / 29.8 F1, the same as zero-shot (33.4 / 28.1). Understanding dialect does not give triage skill.
- **D→M vs M:**
  - dialect F1 89.6 vs 84.7, **+4.9** (CI > 0 in 10 of 14 models);
  - triplet ranking 95.8 vs 93.3.
- **The control:** control→M (same data size, no dialect) is *worse* than M on dialect (79.6). D→M beats control→M on ranking by +3.5 (CI > 0 in 8 of 14, never < 0). So the gain comes from seeing dialect, not from extra training.
- **Translate first:** D translates → M scores 88.2 vs 85.0 on the raw dialect. That is +3.2 F1 but only +1.0 in ranking (CI > 0 in 3 of 14). Translation helps less than merging D.
- **Solid?** Yes for the direction; effect sizes vary by model.

### E3. What if we had labelled dialect training data? (same reports)

- **M-dia:**
  - beats M on dialect in 14 of 14 models (+6.9 F1);
  - can lose on Standard.
- **M-both:** 95.4 / 93.7, best on both.
- **Meaning:** labelled dialect mental-health data almost closes the gap. The paper's real question is what to do **without** such data, which is the realistic case.

### E4. Is the gap just a calibration bias? ([reports/poc_mh_fair.md](reports/poc_mh_fair.md))

- **How:** label-free calibration and the triplet ranking test.
- **Found:**
  - calibration closes only about 1 F1 point for M;
  - the ranking gap remains (13 of 14 models).
- **Meaning:** the gap is not only a bias. Dialect messages are partly **mis-ranked**.

### E5. Is the risk information missing, or just not read out? ([reports/mech_probe.md](reports/mech_probe.md))

- **How:** frozen-model ridge probes per layer, using the `pmean` view on 14 models.
- **Found:**

  | probe | F1 on dialect | triplet ranking |
  |---|---|---|
  | trained on Standard | 54–92 | 89–97 on dialect (vs 97.5–100 on Standard) |
  | trained on dialect | 95–98 | |
  | trained on 4 dialects, tested on the unseen 5th | 94.5–98.4 | |

  - **The information is present.** Probes trained on dialect, even on an unseen dialect, read risk at mid layers. Layer-0 "bag of tokens" probes reach 83–98, and for the TituLLM models layer 0 is already near the top. So the claim is "present and readable", not "built by deep layers" in every model.
  - **The Standard probe's F1 loss is mostly calibration.** Label-free centring lifts its dialect F1 to 85–96.
  - **A real ranking residual remains:** 3–9 points between Standard and dialect for a Standard-trained reader.
- **Probe vs fine-tuned M** (3 models, bootstrap): the probe already beats M on Standard (+2.5 to +7.0 F1). Its dialect-specific advantage (gap difference) is −0.2 / +0.4 / −3.4, significant only for Llama.
- **Solid?** Yes, the information-is-present result holds in all 14 models.

### E6. Dead ends and retracted claims (kept here so they are not re-proposed)

- **Layer-restricted LoRA** (`mupper50` / `mlower50`, same parameter count): upper-only is worse everywhere and lower-only is never better than M. Dead end.
- **"Dialect is a direction" (retracted 2026-11-17):**
  - *What looked true:* the 5 dialects' mean offsets from Standard point the same way (cosine .87–.95). Shifting a dialect by the other 4 dialects' offset fixes its F1 as well as its own offset does.
  - *Control 1:* Standard text with 10% character noise moves the representation in nearly the same direction (cos .85–.90).
  - *Control 2:* a shift along a shuffled-words direction fixes dialect F1 just as well on 2 of 3 models.
  - *Why:* for a linear reader, a constant shift is just a per-variety bias, i.e. calibration. It is a generic "unusual text" offset, not a dialect mechanism.
- **"D fixes the context, not the cues":** this came from Qwen alone and did not hold across models (see E7). Dropped.
- **Exploratory, not pre-registered:** D's gain in upper-layer dialect–Standard alignment tracks D→M's dialect gain across 13 models (Spearman +0.86). This is a correlation only, with metrics chosen after the fact.

### E7. Where in the message does the gap sit: cue words or surrounding wording? ([reports/mech_swap.md](reports/mech_swap.md))

- **How:** for each seed and dialect, build 6 versions by moving the marked cue phrases between varieties:

  | cell | context | cue phrases |
  |---|---|---|
  | SS (original Standard) | Standard | Standard |
  | DD (original dialect) | dialect | dialect |
  | SD | Standard | dialect |
  | DS | dialect | Standard |
  | S0 | Standard | deleted |
  | D0 | dialect | deleted |

  - **Set size:** 4,338 texts and 328 (triplet, dialect) units.
  - **Fairness check:** cue phrases make up the same share of the text in both varieties (36%), so deletion removes the same amount from each.
- **Found** (frozen Standard-trained probe, pooled over 14 models, ranking points):
  - **Gap:** +4.6 [3.7, 5.5], 14 of 14 models.
  - **Split between cues and context:** Standard cues recover +2.8, Standard context recovers +2.7 (both 14 of 14). The two overlap (interaction −1.0), so fixing either one gets more than half way.
  - **With the cues deleted, the gap grows to +7.1** [5.5, 8.6], against +1.6 for a dialect-trained probe. The blind spot is risk carried **outside** the marked cue phrases.
  - **Fine-tuned M behaves like a cue detector** (3 models): deleting the cues costs it 9–10 points, against 4–7 for probes.
  - **D→M vs M:** less cue-dependent (−3.0 points in the deletion cost, significant); the overall gap is −1.2 (n.s.).
- **Caveats:**
  - the swapped and deleted texts are artificial;
  - the dialect cue alignment comes from Gemini;
  - the cue spans are incomplete: Standard text still ranks at 88–99 with every marked cue deleted.

### E8. Does it hold on real messages? Explicit vs hinted seeds ([reports/mech_cuetype.md](reports/mech_cuetype.md), pre-registered in [reports/cuedrop_prereg.md](reports/cuedrop_prereg.md))

- **How:** the seeds' own `cue_type` label (101 explicit, 100 hinted). Compare the dialect gap on hinted items with the gap on explicit items (DiD = gap hinted − gap explicit). The prediction was written down before looking.
- **Found** (risk-tier F1, pooled over 14 models):

  | reader | DiD | after label-free calibration (post hoc) |
  |---|---|---|
  | M | **+3.9** [0.5, 7.5], 13 of 14 models | **+3.7** [1.1, 6.3] |
  | D→M | **+3.4** [0.6, 6.3], 11 of 14 | **+3.3** [1.2, 5.5] |
  | probe trained on Standard | **+8.9** [4.0, 14.0], 14 of 14 | +2.1 [−0.8, 4.8] |
  | probe trained on dialect (control) | −0.1 | −0.2 |

  - **The clinical number:** M's dialect high-risk recall is **86.6% when risk is explicit vs 71.4% when it is hinted**.
  - **The drafts kept the hints.** The dialect-trained probe reads hinted dialect messages almost as well as explicit ones.
  - **The hinted blind spot is in the fine-tuned classifiers.** For the frozen probe, most of it was calibration.
  - **We cannot yet say fine-tuning causes it:** the probe and M also read the model at different points.
- **Solid?** The pre-registered test passed for 3 of 3 predicted readers, and the control was null. M's CI is wide. Repeat on gold text and with more training seeds.

### E9. Mitigation: cue dropout (running) ([reports/cuedrop_prereg.md](reports/cuedrop_prereg.md))

- **Idea:** M learns the cue phrases as a shortcut (E7) and fails on hinted dialect risk (E8). So in training, delete all of a message's marked cue phrases with probability 0.5, re-drawn each epoch, and force the model to read the rest.
- **Design:** everything else is identical to M (data, steps, order, initialisation), so each comparison is paired.
- **Runs:** `mlora_cd50` vs `mlora` and `vthenm_cd50` vs `vthenm` on the 3 Stage 0 models. Restarted 2026-11-19 after the first attempt was killed overnight.
- **Success criteria (written before any result):**
  - **primary:** pooled dialect ranking gap shrinks, CI excluding 0, with no more than 2 F1 lost on Standard;
  - **secondary:** the hinted gap (E8) shrinks and hinted dialect recall rises.
- **Verdict commands:** `python -m src.mech.cuedrop` and `python -m src.mech.cuetype --systems mlora,vthenm,mlora_cd50,vthenm_cd50`.
- **Prediction stated in advance:** uncertain. The frozen probe already reads context more than M but still has the larger cue-deleted gap, so plain cue dropout may not transfer to dialect. D→M with cue dropout is the arm more likely to help.

---

## 7. What we found: the current story

1. **Dialect hurts risk triage.** Models trained on Standard lose about 11 F1 points and about 16 points of high-risk recall on dialect versions of the same messages (14 models).
2. **The information is there; reading it out fails.** Probes trained on dialect, even on an unseen dialect, read risk at 94.5–98 F1 from the same frozen model. Much of the Standard reader's F1 loss is a calibration bias. A 3–9 point ranking error remains.
3. **Dialect knowledge helps, translation helps less, more training alone does not.** D→M beats M and beats the matched copy control. Translating first gives smaller gains.
4. **The blind spot is risk that is not stated outright:**
   - in the synthetic swap test, the gap is largest when the marked cue phrases are removed;
   - on real seeds, the dialect gap is larger for hinted than for explicit risk in fine-tuned classifiers, and this survives calibration;
   - in dialect, M misses about 3 in 10 hinted high-risk messages.
5. **Fine-tuned classifiers lean on cue phrases.** This motivates the cue-dropout fix (verdict pending).

**Claims we do not make:**
- dialect is a "direction" in the model (retracted, E6);
- layer-targeted LoRA helps (dead end);
- Gemini flattens dialect (not shown on matched sentences, §4.4).

**Closest prior work to position against:**
- "When Alignment Hurts" (arXiv 2508.12803; Arabic, generation);
- LinguaMap (arXiv 2601.20009; languages);
- language-vector work: Pires et al. 2019, Libovický et al. 2020;
- batch calibration;
- shortcut learning;
- counterfactual and rationale-masking augmentation (closest to cue dropout; check novelty);
- output standardisation: Fleisig et al. EMNLP 2024; AL-QASIDA, Findings ACL 2025.

---

## 8. What is missing before submission

| item | why it matters |
|---|---|
| Native-corrected (gold) dialect text, at least a subset, and re-running E1, E7, E8 on it | Reviewers' first objection: all results are on Gemini drafts |
| Clinician sign-off on labels | Labels are drafts |
| Cue-dropout verdict (E9) | The mitigation section; if null, a second fix or a reframing |
| 2 more training seeds on the 3 Stage 0 models | One seed so far; M's hinted CI is wide |
| One 7–8B model (Qwen3-8B with QLoRA) | Largest model is 3B |
| Literature and novelty check (§7 list) | Cue dropout resembles known augmentation methods |
| IRB approval before annotators see data; content warning for annotators | Ethics; required by the guideline |
| Data-release decision (GitHub repo is public; data must not go there) | Owner's choice: private repo, separate repo, or code only |
| The paper draft itself | Nothing written yet |

**Threats to validity to state in the paper:**
- silver text and draft labels;
- small n (67 triplets);
- one training seed;
- small models only;
- cue spans incomplete and aligned by Gemini;
- swap texts are artificial;
- the explicit/hinted label was made by the seed authors, not validated independently.

---

## 9. Reproduce

**On the BRAC DGX Spark: everything, in order, with one script.** See [RERUN.md](RERUN.md): `bash run_all.sh smoke`, then `bash run_all.sh`. The commands below are what it runs, stage by stage. Exploratory scripts are in [src/mech/extra/](src/mech/extra/).

```
# Part 1
python -m src.seeds export && python -m src.seeds inspect          # seeds -> jsonl + report
python -m src.draft --stage poc ... --confirm-spend                  # paid: dialect drafts (done, $1.83)
python -m src.mt.report --dialect chittagong                         # Vashantor MT baselines
python -m src.curation.export_xlsx                                   # round-1 correction files

# Part 2 (local GPU, no API cost)
python -m src.poc.run_queue --systems zeroshot,mlora,vlora,vthenm,cthenm,mtrans,dlora,mix --first priority
python -m src.poc.mh_report && python -m src.poc.mh_fair             # E1-E4
bash data/poc/mech/run_probe_all.sh && python -m src.mech.probe_report   # E5
python -m src.mech.swap build                                        # E7: swap set
bash data/poc/mech/run_swap.sh && python -m src.mech.swap report --models <all> --readers probe_std,probe_dia,mlora,vthenm
python -m src.mech.cuetype                                           # E8
bash data/poc/mech/run_cuedrop.sh && python -m src.mech.cuedrop      # E9
```

Data, model outputs, adapters and feature caches are not in git. The pipeline README is [README.md](README.md).

## 10. Where things live

| report | experiment |
|---|---|
| [reports/seed_inspect.md](reports/seed_inspect.md) | seed counts and issues (§4.1) |
| [reports/vashantor_summary.md](reports/vashantor_summary.md), [vashantor_chittagong.md](reports/vashantor_chittagong.md) | drafter quality (§4.4) |
| [reports/poc_mh.md](reports/poc_mh.md) | E1–E3 |
| [reports/poc_mh_fair.md](reports/poc_mh_fair.md) | E2, E4 (calibrated F1, triplet test) |
| [reports/mech_probe.md](reports/mech_probe.md) | E5 |
| [reports/mech_swap.md](reports/mech_swap.md) | E7 |
| [reports/mech_cuetype.md](reports/mech_cuetype.md) | E8 |
| [reports/cuedrop_prereg.md](reports/cuedrop_prereg.md) | pre-registrations for E8 and E9, with dated deviations |
| reports/mech_cuedrop.md | E9 verdict (written when the run finishes) |
