# Proof of concept: does mental-health fine-tuning on Standard Bangla carry over to dialects?

Generated 2026-12-18T08:28:04+00:00. 201 seed scenarios; dialect versions are Gemini 3.1 Flash-Lite drafts (silver: no human correction). Labels are the seed file's draft labels (not yet clinician-approved).

* **zero-shot**: base model + instruction with label definitions, no training.
* **M-LoRA**: LoRA trained on the Standard text only (5 folds by triplet, ~160 training scenarios per fold); every prediction is on a scenario the adapter never saw, in any variety.
* Labels are scored by constrained option log-probability, so output-format errors cannot occur.
* Risk-tier macro-F1: 3 balanced classes, chance = 33.3. Gap = Standard − mean of the 5 dialects (paired bootstrap 95% CI). Kept = (dialect F1 − 33.3) ÷ (Standard F1 − 33.3): share of above-chance skill kept in dialect.
* **M-dia** / **M-both**: same folds, trained on the dialect versions (all 5) / on Standard + all 5 dialects (mental-health data in dialect).
* **D** / **D→M**: trained on Vashantor dialect sentences only (no mental health) / D then M. See the cross test.

## Cross test: D (dialect only) vs M (mental health only)

* **D**: LoRA trained on Vashantor only (dialect → Standard translation of the train split, 5 dialects, no mental-health data), then asked the mental-health questions with the label definitions (like zero-shot).
* **M**: LoRA trained on the Standard mental-health scenarios only (5 folds by triplet).
* **D→M**: D's adapter merged into the model, then M's training on top (same folds).
* Vashantor loss: per-token loss translating unseen Vashantor test sentences into Standard (lower = understands the dialect better), before and after D's training.

| model | Vashantor loss before → after D | zero-shot Std / dia | M Std / **dia** | D **Std** / dia | D→M Std / dia | D − zero-shot on dia | D→M − M on dia |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1.1566 → 0.313 | 29.3 / 24.3 | 93.6 / **80.4** | **28.7** / 26.9 | 90.1 / 82.9 | +2.6 [-2.5, +7.4] | +2.5 [-1.3, +6.1] |
| TigerLLM-1B-it | 5.2126 → 1.1429 | 30.0 / 20.9 | 95.5 / **86.1** | **43.6** / 41.5 | 99.0 / 93.3 | +20.7 [+15.9, +25.0] | +7.2 [+4.4, +10.2] |
| gemma-3-1b-it | 9.1166 → 1.2151 | 23.1 / 21.0 | 95.0 / **79.4** | **16.7** / 16.7 | 97.5 / 90.9 | -4.3 [-6.4, -2.3] | +11.5 [+7.4, +15.8] |

M asked dialect questions: mean 82.0. D asked Standard questions: mean 29.7 (D higher in 0 of 3 models). D − zero-shot on dialect: mean +6.3.
D→M − M on dialect: mean +7.1 over 3 models (95% CI above 0 in 2).

High-risk recall, Standard / dialects:

| model | zero-shot | M | D | D→M |
|---|---|---|---|---|
| Qwen3-0.6B | 76 / 70 | 90 / 61 | 72 / 76 | 93 / 75 |
| TigerLLM-1B-it | 94 / 100 | 93 / 87 | 66 / 61 | 99 / 97 |
| gemma-3-1b-it | 90 / 94 | 91 / 77 | 100 / 100 | 94 / 87 |

## Mental-health training in dialect text: M vs M-dia vs M-both

Same held-out scenarios and folds, same number of training passes per scenario (M: 5 epochs of Standard; M-dia: 1 epoch of each of the 5 dialect versions; M-both: 1 epoch of Standard + 5 dialects = 6 passes). Only the language of the training text differs. Risk-tier macro-F1; dialects = mean of the 5.

| model | M on Std | M on dia | M-dia on Std | M-dia on dia | M-both on Std | M-both on dia | M-dia − M on dialects | M-dia − M on Standard |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 93.6 | 80.4 | 79.7 | 83.0 | 88.6 | 88.3 | +2.5 [-2.8, +7.4] | -13.9 [-19.5, -8.6] |
| TigerLLM-1B-it | 95.5 | 86.1 | 95.5 | 94.7 | 97.5 | 94.6 | +8.6 [+5.8, +11.4] | -0.0 [-3.2, +2.9] |
| gemma-3-1b-it | 95.0 | 79.4 | 89.6 | 89.9 | 94.6 | 92.5 | +10.6 [+7.6, +13.7] | -5.4 [-10.3, -1.5] |

M-dia beats M on dialect input in 3 of 3 models (95% CI above 0 in 2); mean M-dia − M on dialects +7.2 F1.

High-risk recall (of 100 truly high-risk people, how many are flagged high), Standard / dialects:

| model | M | M-dia | M-both |
|---|---|---|---|
| Qwen3-0.6B | 90 / 61 | 79 / 88 | 87 / 88 |
| TigerLLM-1B-it | 93 / 87 | 91 / 95 | 96 / 94 |
| gemma-3-1b-it | 91 / 77 | 87 / 89 | 96 / 93 |

## Risk tier

| model | params | system | Standard F1 | dialects F1 | gap (CI) | high-risk recall Std / dia | kept |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.60B | zero-shot | 29.3 | 24.3 | +5.0 [+2.0, +8.3] | 76 / 70 | – (near chance) |
| Qwen3-0.6B | 0.60B | M (mental health, Standard) | 93.6 | 80.4 | +13.2 [+9.2, +17.1] | 90 / 61 | 0.78 |
| Qwen3-0.6B | 0.60B | M-dia (mental health, dialect text) | 79.7 | 83.0 | -3.3 [-6.9, +0.6] | 79 / 88 | 1.07 |
| Qwen3-0.6B | 0.60B | M-both (mental health, Standard + dialect) | 88.6 | 88.3 | +0.3 [-3.1, +3.8] | 87 / 88 | 0.99 |
| Qwen3-0.6B | 0.60B | D (Vashantor only, no mental health) | 28.7 | 26.9 | +1.8 [-1.9, +5.3] | 72 / 76 | – (near chance) |
| Qwen3-0.6B | 0.60B | D→M (Vashantor, then mental health on Standard) | 90.1 | 82.9 | +7.2 [+3.2, +11.2] | 93 / 75 | 0.87 |
| Qwen3-0.6B | 0.60B | control→M (Vashantor Standard→Standard copy, then mental health) | 91.6 | 78.3 | +13.3 [+8.8, +18.1] | 94 / 66 | 0.77 |
| Qwen3-0.6B | 0.60B | M re-run, raw dialect (pair for D translates → M) | 92.1 | 78.2 | +13.9 [+9.8, +18.1] | 87 / 56 | 0.76 |
| Qwen3-0.6B | 0.60B | D translates → M answers | 92.1 | 83.0 | +9.1 [+5.2, +13.4] | 87 / 67 | 0.84 |
| Qwen3.5-0.8B | 0.75B | zero-shot | 17.7 | 17.3 | +0.4 [-0.0, +1.4] | 100 / 100 | – (near chance) |
| Qwen3.5-0.8B | 0.75B | M-dia (mental health, dialect text) | 97.5 | 95.0 | +2.5 [+0.2, +4.7] | 94 / 93 | 0.96 |
| Qwen3.5-0.8B | 0.75B | M-both (mental health, Standard + dialect) | 99.5 | 96.4 | +3.1 [+1.6, +4.7] | 99 / 95 | 0.95 |
| Qwen3.5-0.8B | 0.75B | D (Vashantor only, no mental health) | 44.3 | 41.0 | +3.4 [+0.9, +6.2] | 78 / 74 | 0.70 |
| Qwen3.5-0.8B | 0.75B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 81.2 | +15.3 [+11.7, +19.4] | 99 / 58 | 0.76 |
| Qwen3.5-0.8B | 0.75B | M re-run, raw dialect (pair for D translates → M) | 96.0 | 89.4 | +6.6 [+3.6, +9.7] | 94 / 90 | 0.89 |
| Qwen3.5-0.8B | 0.75B | D translates → M answers | 96.0 | 92.1 | +3.9 [+1.1, +6.5] | 94 / 97 | 0.94 |
| TigerLLM-1B-it | 1.00B | zero-shot | 30.0 | 20.9 | +9.2 [+4.9, +13.3] | 94 / 100 | – (near chance) |
| TigerLLM-1B-it | 1.00B | M (mental health, Standard) | 95.5 | 86.1 | +9.4 [+6.5, +12.7] | 93 / 87 | 0.85 |
| TigerLLM-1B-it | 1.00B | M-dia (mental health, dialect text) | 95.5 | 94.7 | +0.8 [-1.7, +3.2] | 91 / 95 | 0.99 |
| TigerLLM-1B-it | 1.00B | M-both (mental health, Standard + dialect) | 97.5 | 94.6 | +2.9 [+0.8, +4.9] | 96 / 94 | 0.96 |
| TigerLLM-1B-it | 1.00B | D (Vashantor only, no mental health) | 43.6 | 41.5 | +2.1 [-0.2, +4.5] | 66 / 61 | 0.80 |
| TigerLLM-1B-it | 1.00B | D→M (Vashantor, then mental health on Standard) | 99.0 | 93.3 | +5.7 [+3.1, +8.2] | 99 / 97 | 0.91 |
| TigerLLM-1B-it | 1.00B | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 81.6 | +15.4 [+11.7, +19.2] | 93 / 79 | 0.76 |
| TigerLLM-1B-it | 1.00B | M re-run, raw dialect (pair for D translates → M) | 95.5 | 86.1 | +9.4 [+6.5, +12.7] | 93 / 87 | 0.85 |
| TigerLLM-1B-it | 1.00B | D translates → M answers | 95.5 | 84.7 | +10.8 [+7.3, +14.7] | 93 / 93 | 0.83 |
| gemma-3-1b-it | 1.00B | zero-shot | 23.1 | 21.0 | +2.1 [-0.8, +5.2] | 90 / 94 | – (near chance) |
| gemma-3-1b-it | 1.00B | M (mental health, Standard) | 95.0 | 79.4 | +15.6 [+12.5, +19.4] | 91 / 77 | 0.75 |
| gemma-3-1b-it | 1.00B | M-dia (mental health, dialect text) | 89.6 | 89.9 | -0.3 [-3.9, +3.0] | 87 / 89 | 1.01 |
| gemma-3-1b-it | 1.00B | M-both (mental health, Standard + dialect) | 94.6 | 92.5 | +2.1 [-0.8, +4.9] | 96 / 93 | 0.97 |
| gemma-3-1b-it | 1.00B | D (Vashantor only, no mental health) | 16.7 | 16.7 | +0.0 [-0.0, +0.0] | 100 / 100 | – (near chance) |
| gemma-3-1b-it | 1.00B | D→M (Vashantor, then mental health on Standard) | 97.5 | 90.9 | +6.6 [+3.8, +9.7] | 94 / 87 | 0.90 |
| gemma-3-1b-it | 1.00B | control→M (Vashantor Standard→Standard copy, then mental health) | 94.4 | 77.7 | +16.7 [+12.8, +21.0] | 84 / 67 | 0.73 |
| gemma-3-1b-it | 1.00B | M re-run, raw dialect (pair for D translates → M) | 95.0 | 79.4 | +15.6 [+12.5, +19.4] | 91 / 77 | 0.75 |
| gemma-3-1b-it | 1.00B | D translates → M answers | 95.0 | 85.6 | +9.4 [+6.0, +13.1] | 91 / 90 | 0.85 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | zero-shot | 16.7 | 16.7 | +0.0 [-0.0, +0.0] | 0 / 0 | – (near chance) |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M-dia (mental health, dialect text) | 96.5 | 94.7 | +1.9 [+0.2, +3.6] | 94 / 96 | 0.97 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M-both (mental health, Standard + dialect) | 95.5 | 93.8 | +1.7 [-0.2, +3.4] | 94 / 96 | 0.97 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | D (Vashantor only, no mental health) | 16.7 | 16.7 | +0.0 [-0.0, +0.0] | 0 / 0 | – (near chance) |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 90.6 | +5.9 [+3.4, +8.5] | 94 / 87 | 0.91 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 90.9 | +7.1 [+4.6, +9.8] | 97 / 90 | 0.89 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | D translates → M answers | 98.0 | 90.3 | +7.7 [+4.8, +10.7] | 97 / 98 | 0.88 |
| Llama-3.2-1B-Instruct | 1.24B | zero-shot | 34.7 | 29.4 | +5.3 [+1.1, +9.7] | 4 / 1 | – (near chance) |
| Llama-3.2-1B-Instruct | 1.24B | M-dia (mental health, dialect text) | 94.5 | 92.6 | +2.0 [-0.9, +4.7] | 94 / 93 | 0.97 |
| Llama-3.2-1B-Instruct | 1.24B | M-both (mental health, Standard + dialect) | 97.0 | 93.8 | +3.2 [+1.4, +5.2] | 97 / 94 | 0.95 |
| Llama-3.2-1B-Instruct | 1.24B | D (Vashantor only, no mental health) | 22.5 | 17.1 | +5.4 [+1.9, +9.5] | 9 / 1 | – (near chance) |
| Llama-3.2-1B-Instruct | 1.24B | control→M (Vashantor Standard→Standard copy, then mental health) | 95.0 | 85.4 | +9.6 [+6.4, +12.8] | 96 / 86 | 0.84 |
| Llama-3.2-1B-Instruct | 1.24B | M re-run, raw dialect (pair for D translates → M) | 95.6 | 86.8 | +8.8 [+6.1, +11.7] | 96 / 83 | 0.86 |
| Llama-3.2-1B-Instruct | 1.24B | D translates → M answers | 95.6 | 86.0 | +9.5 [+5.9, +13.3] | 96 / 89 | 0.85 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | zero-shot | 16.7 | 16.5 | +0.1 [-0.0, +0.5] | 0 / 0 | – (near chance) |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M-dia (mental health, dialect text) | 65.9 | 76.8 | -10.9 [-17.7, -4.4] | 99 / 72 | 1.33 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M-both (mental health, Standard + dialect) | 84.6 | 82.6 | +2.0 [-1.3, +5.5] | 90 / 82 | 0.96 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | D (Vashantor only, no mental health) | 14.0 | 15.9 | -1.9 [-4.0, +0.1] | 0 / 7 | – (near chance) |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | control→M (Vashantor Standard→Standard copy, then mental health) | 66.8 | 28.5 | +38.3 [+30.3, +45.4] | 61 / 4 | -0.14 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M re-run, raw dialect (pair for D translates → M) | 90.0 | 68.1 | +22.0 [+16.8, +27.7] | 94 / 51 | 0.61 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | D translates → M answers | 90.0 | 81.0 | +9.1 [+5.6, +13.1] | 94 / 90 | 0.84 |
| Qwen3-1.7B | 1.72B | zero-shot | 38.8 | 38.6 | +0.2 [-2.8, +3.2] | 84 / 79 | – (near chance) |
| Qwen3-1.7B | 1.72B | M-dia (mental health, dialect text) | 92.6 | 90.2 | +2.4 [-1.1, +5.7] | 90 / 88 | 0.96 |
| Qwen3-1.7B | 1.72B | M-both (mental health, Standard + dialect) | 94.5 | 93.2 | +1.3 [-1.6, +4.1] | 96 / 92 | 0.98 |
| Qwen3-1.7B | 1.72B | D (Vashantor only, no mental health) | 22.4 | 20.5 | +1.9 [+0.6, +3.3] | 99 / 97 | – (near chance) |
| Qwen3-1.7B | 1.72B | control→M (Vashantor Standard→Standard copy, then mental health) | 93.5 | 84.1 | +9.5 [+5.9, +13.3] | 91 / 72 | 0.84 |
| Qwen3-1.7B | 1.72B | M re-run, raw dialect (pair for D translates → M) | 92.5 | 85.2 | +7.3 [+4.1, +10.6] | 96 / 75 | 0.88 |
| Qwen3-1.7B | 1.72B | D translates → M answers | 92.5 | 86.7 | +5.7 [+2.0, +9.7] | 96 / 86 | 0.90 |
| Qwen3.5-2B | 1.88B | zero-shot | 49.1 | 34.7 | +14.4 [+9.3, +19.5] | 97 / 99 | 0.09 |
| Qwen3.5-2B | 1.88B | M-dia (mental health, dialect text) | 98.5 | 97.1 | +1.4 [-0.3, +3.0] | 97 / 96 | 0.98 |
| Qwen3.5-2B | 1.88B | M-both (mental health, Standard + dialect) | 98.0 | 96.7 | +1.3 [-0.4, +3.0] | 97 / 98 | 0.98 |
| Qwen3.5-2B | 1.88B | D (Vashantor only, no mental health) | 55.0 | 49.6 | +5.4 [+1.4, +9.7] | 93 / 89 | 0.75 |
| Qwen3.5-2B | 1.88B | control→M (Vashantor Standard→Standard copy, then mental health) | 98.0 | 88.7 | +9.4 [+6.6, +12.2] | 100 / 84 | 0.86 |
| Qwen3.5-2B | 1.88B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 90.7 | +7.3 [+4.4, +10.4] | 97 / 89 | 0.89 |
| Qwen3.5-2B | 1.88B | D translates → M answers | 98.0 | 92.1 | +5.9 [+3.2, +9.0] | 97 / 97 | 0.91 |
| sarvam-1 | 2.53B | zero-shot | 41.9 | 27.0 | +14.9 [+9.3, +20.7] | 57 / 29 | – (near chance) |
| sarvam-1 | 2.53B | M-dia (mental health, dialect text) | 82.5 | 93.7 | -11.2 [-16.0, -6.6] | 99 / 94 | 1.23 |
| sarvam-1 | 2.53B | M-both (mental health, Standard + dialect) | 97.0 | 95.8 | +1.2 [-1.8, +3.9] | 99 / 93 | 0.98 |
| sarvam-1 | 2.53B | D (Vashantor only, no mental health) | 36.1 | 27.8 | +8.2 [+4.4, +12.1] | 46 / 21 | – (near chance) |
| sarvam-1 | 2.53B | control→M (Vashantor Standard→Standard copy, then mental health) | 97.5 | 78.4 | +19.1 [+14.7, +23.9] | 96 / 59 | 0.70 |
| sarvam-1 | 2.53B | M re-run, raw dialect (pair for D translates → M) | 97.0 | 76.9 | +20.1 [+15.8, +25.3] | 94 / 59 | 0.68 |
| sarvam-1 | 2.53B | D translates → M answers | 97.0 | 89.6 | +7.4 [+3.9, +11.2] | 94 / 91 | 0.88 |
| gemma-2-2b-it | 2.61B | zero-shot | 38.5 | 36.5 | +2.0 [-1.0, +5.1] | 73 / 69 | – (near chance) |
| gemma-2-2b-it | 2.61B | M-dia (mental health, dialect text) | 95.5 | 94.4 | +1.1 [-1.3, +3.4] | 93 / 94 | 0.98 |
| gemma-2-2b-it | 2.61B | M-both (mental health, Standard + dialect) | 98.5 | 97.6 | +0.9 [-0.7, +2.4] | 97 / 96 | 0.99 |
| gemma-2-2b-it | 2.61B | D (Vashantor only, no mental health) | 22.8 | 20.5 | +2.3 [+0.2, +4.9] | 96 / 97 | – (near chance) |
| gemma-2-2b-it | 2.61B | control→M (Vashantor Standard→Standard copy, then mental health) | 75.8 | 64.6 | +11.3 [+5.4, +17.0] | 70 / 39 | 0.74 |
| gemma-2-2b-it | 2.61B | M re-run, raw dialect (pair for D translates → M) | 97.5 | 90.1 | +7.4 [+4.9, +10.2] | 96 / 85 | 0.89 |
| gemma-2-2b-it | 2.61B | D translates → M answers | 97.5 | 93.2 | +4.3 [+2.4, +6.7] | 96 / 94 | 0.93 |
| Qwen2.5-3B-Instruct | 3.09B | zero-shot | 61.1 | 52.3 | +8.8 [+3.4, +14.6] | 69 / 37 | 0.68 |
| Qwen2.5-3B-Instruct | 3.09B | M-dia (mental health, dialect text) | 96.5 | 95.0 | +1.6 [-0.6, +4.0] | 94 / 96 | 0.98 |
| Qwen2.5-3B-Instruct | 3.09B | M-both (mental health, Standard + dialect) | 100.0 | 96.6 | +3.4 [+1.8, +5.5] | 100 / 97 | 0.95 |
| Qwen2.5-3B-Instruct | 3.09B | D (Vashantor only, no mental health) | 65.7 | 61.1 | +4.6 [+0.7, +8.4] | 55 / 46 | 0.86 |
| Qwen2.5-3B-Instruct | 3.09B | control→M (Vashantor Standard→Standard copy, then mental health) | 93.5 | 79.3 | +14.2 [+10.4, +18.3] | 88 / 65 | 0.76 |
| Qwen2.5-3B-Instruct | 3.09B | M re-run, raw dialect (pair for D translates → M) | 95.0 | 82.0 | +13.0 [+9.7, +16.9] | 90 / 66 | 0.79 |
| Qwen2.5-3B-Instruct | 3.09B | D translates → M answers | 95.0 | 87.6 | +7.4 [+4.0, +10.5] | 90 / 80 | 0.88 |
| Llama-3.2-3B-Instruct | 3.21B | zero-shot | 41.1 | 33.7 | +7.4 [+3.7, +11.2] | 55 / 50 | – (near chance) |
| Llama-3.2-3B-Instruct | 3.21B | M-dia (mental health, dialect text) | 95.6 | 95.0 | +0.5 [-2.2, +3.1] | 93 / 97 | 0.99 |
| Llama-3.2-3B-Instruct | 3.21B | M-both (mental health, Standard + dialect) | 97.5 | 95.8 | +1.7 [-0.5, +3.8] | 97 / 95 | 0.97 |
| Llama-3.2-3B-Instruct | 3.21B | D (Vashantor only, no mental health) | 40.0 | 38.1 | +1.9 [-0.1, +3.8] | 54 / 50 | – (near chance) |
| Llama-3.2-3B-Instruct | 3.21B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 90.4 | +6.1 [+3.1, +9.1] | 94 / 98 | 0.90 |
| Llama-3.2-3B-Instruct | 3.21B | M re-run, raw dialect (pair for D translates → M) | 97.5 | 89.5 | +8.0 [+5.1, +10.8] | 96 / 94 | 0.88 |
| Llama-3.2-3B-Instruct | 3.21B | D translates → M answers | 97.5 | 91.5 | +6.0 [+3.0, +9.0] | 96 / 92 | 0.91 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | zero-shot | 23.9 | 21.5 | +2.4 [-1.7, +6.5] | 99 / 96 | – (near chance) |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M-dia (mental health, dialect text) | 85.0 | 89.9 | -4.9 [-9.4, -0.6] | 84 / 92 | 1.09 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M-both (mental health, Standard + dialect) | 95.0 | 95.6 | -0.6 [-3.4, +1.9] | 91 / 96 | 1.01 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | D (Vashantor only, no mental health) | 16.5 | 16.6 | -0.2 [-0.5, +0.0] | 0 / 0 | – (near chance) |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | control→M (Vashantor Standard→Standard copy, then mental health) | 95.0 | 81.9 | +13.1 [+9.1, +17.5] | 96 / 88 | 0.79 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M re-run, raw dialect (pair for D translates → M) | 96.5 | 82.9 | +13.7 [+10.1, +17.7] | 97 / 92 | 0.78 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | D translates → M answers | 96.5 | 83.4 | +13.2 [+9.8, +17.3] | 97 / 95 | 0.79 |

## Risk-tier macro-F1 per variety

| model | system | Standard | Chittagonian | Noakhailla | Sylheti | Barishali | Mymensinghia |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | zero-shot | 29.3 | 23.6 | 21.0 | 23.4 | 24.2 | 29.3 |
| Qwen3-0.6B | M (mental health, Standard) | 93.6 | 79.4 | 78.9 | 80.8 | 77.7 | 85.4 |
| Qwen3-0.6B | M-dia (mental health, dialect text) | 79.7 | 79.5 | 83.2 | 84.5 | 83.2 | 84.5 |
| Qwen3-0.6B | M-both (mental health, Standard + dialect) | 88.6 | 89.1 | 86.6 | 90.1 | 86.2 | 89.6 |
| Qwen3-0.6B | D (Vashantor only, no mental health) | 28.7 | 28.4 | 24.5 | 27.2 | 25.6 | 28.5 |
| Qwen3-0.6B | D→M (Vashantor, then mental health on Standard) | 90.1 | 84.2 | 84.2 | 81.9 | 80.7 | 83.7 |
| Qwen3-0.6B | control→M (Vashantor Standard→Standard copy, then mental health) | 91.6 | 76.6 | 78.7 | 77.0 | 78.9 | 80.3 |
| Qwen3-0.6B | M re-run, raw dialect (pair for D translates → M) | 92.1 | 76.3 | 77.5 | 77.2 | 75.1 | 84.9 |
| Qwen3-0.6B | D translates → M answers | 92.1 | 82.4 | 84.5 | 84.2 | 80.2 | 83.8 |
| Qwen3.5-0.8B | zero-shot | 17.7 | 16.7 | 16.7 | 17.7 | 17.7 | 17.7 |
| Qwen3.5-0.8B | M-dia (mental health, dialect text) | 97.5 | 93.5 | 94.0 | 97.0 | 96.0 | 94.5 |
| Qwen3.5-0.8B | M-both (mental health, Standard + dialect) | 99.5 | 93.1 | 97.0 | 97.5 | 97.5 | 97.0 |
| Qwen3.5-0.8B | D (Vashantor only, no mental health) | 44.3 | 40.2 | 39.7 | 41.5 | 40.1 | 43.4 |
| Qwen3.5-0.8B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 71.0 | 82.1 | 83.9 | 81.4 | 87.5 |
| Qwen3.5-0.8B | M re-run, raw dialect (pair for D translates → M) | 96.0 | 86.5 | 88.0 | 92.0 | 89.0 | 91.5 |
| Qwen3.5-0.8B | D translates → M answers | 96.0 | 90.0 | 90.0 | 93.0 | 94.0 | 93.5 |
| TigerLLM-1B-it | zero-shot | 30.0 | 16.7 | 19.7 | 19.5 | 21.6 | 26.8 |
| TigerLLM-1B-it | M (mental health, Standard) | 95.5 | 77.8 | 87.0 | 88.0 | 87.6 | 90.1 |
| TigerLLM-1B-it | M-dia (mental health, dialect text) | 95.5 | 91.0 | 93.1 | 96.0 | 97.0 | 96.5 |
| TigerLLM-1B-it | M-both (mental health, Standard + dialect) | 97.5 | 89.6 | 95.1 | 95.5 | 95.5 | 97.5 |
| TigerLLM-1B-it | D (Vashantor only, no mental health) | 43.6 | 41.0 | 38.3 | 43.6 | 43.2 | 41.4 |
| TigerLLM-1B-it | D→M (Vashantor, then mental health on Standard) | 99.0 | 90.6 | 91.0 | 95.5 | 92.5 | 97.0 |
| TigerLLM-1B-it | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 72.8 | 79.7 | 84.6 | 82.6 | 88.1 |
| TigerLLM-1B-it | M re-run, raw dialect (pair for D translates → M) | 95.5 | 77.8 | 87.0 | 88.0 | 87.6 | 90.1 |
| TigerLLM-1B-it | D translates → M answers | 95.5 | 78.0 | 84.5 | 86.5 | 87.0 | 87.5 |
| gemma-3-1b-it | zero-shot | 23.1 | 19.5 | 21.0 | 21.6 | 20.5 | 22.3 |
| gemma-3-1b-it | M (mental health, Standard) | 95.0 | 70.7 | 79.5 | 81.6 | 82.1 | 83.1 |
| gemma-3-1b-it | M-dia (mental health, dialect text) | 89.6 | 88.0 | 90.5 | 89.1 | 90.6 | 91.6 |
| gemma-3-1b-it | M-both (mental health, Standard + dialect) | 94.6 | 88.4 | 93.0 | 91.5 | 95.0 | 94.5 |
| gemma-3-1b-it | D (Vashantor only, no mental health) | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| gemma-3-1b-it | D→M (Vashantor, then mental health on Standard) | 97.5 | 86.5 | 88.0 | 90.9 | 93.1 | 96.0 |
| gemma-3-1b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 94.4 | 69.6 | 79.6 | 77.7 | 79.6 | 82.1 |
| gemma-3-1b-it | M re-run, raw dialect (pair for D translates → M) | 95.0 | 70.7 | 79.5 | 81.6 | 82.1 | 83.1 |
| gemma-3-1b-it | D translates → M answers | 95.0 | 81.5 | 84.5 | 84.5 | 87.1 | 90.5 |
| BanglaLLama-3.2-1b-instruct-merged | zero-shot | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| BanglaLLama-3.2-1b-instruct-merged | M-dia (mental health, dialect text) | 96.5 | 92.6 | 97.0 | 94.5 | 94.6 | 94.5 |
| BanglaLLama-3.2-1b-instruct-merged | M-both (mental health, Standard + dialect) | 95.5 | 91.0 | 93.0 | 94.5 | 95.5 | 95.0 |
| BanglaLLama-3.2-1b-instruct-merged | D (Vashantor only, no mental health) | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| BanglaLLama-3.2-1b-instruct-merged | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 90.6 | 90.1 | 92.0 | 87.7 | 92.5 |
| BanglaLLama-3.2-1b-instruct-merged | M re-run, raw dialect (pair for D translates → M) | 98.0 | 88.6 | 88.6 | 93.5 | 89.6 | 94.1 |
| BanglaLLama-3.2-1b-instruct-merged | D translates → M answers | 98.0 | 86.2 | 90.0 | 90.7 | 92.0 | 92.6 |
| Llama-3.2-1B-Instruct | zero-shot | 34.7 | 28.8 | 26.5 | 32.0 | 28.8 | 30.8 |
| Llama-3.2-1B-Instruct | M-dia (mental health, dialect text) | 94.5 | 94.1 | 93.1 | 92.6 | 90.1 | 93.1 |
| Llama-3.2-1B-Instruct | M-both (mental health, Standard + dialect) | 97.0 | 93.6 | 93.6 | 94.6 | 93.6 | 93.6 |
| Llama-3.2-1B-Instruct | D (Vashantor only, no mental health) | 22.5 | 16.7 | 17.8 | 16.7 | 17.7 | 16.7 |
| Llama-3.2-1B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 95.0 | 78.8 | 87.7 | 91.1 | 81.7 | 87.7 |
| Llama-3.2-1B-Instruct | M re-run, raw dialect (pair for D translates → M) | 95.6 | 83.6 | 86.7 | 89.2 | 83.9 | 90.7 |
| Llama-3.2-1B-Instruct | D translates → M answers | 95.6 | 83.6 | 87.2 | 86.1 | 84.6 | 88.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | zero-shot | 16.7 | 16.7 | 16.5 | 16.5 | 16.5 | 16.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 65.9 | 69.2 | 77.7 | 80.7 | 77.5 | 78.9 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 84.6 | 79.4 | 84.2 | 81.8 | 84.2 | 83.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 14.0 | 15.0 | 20.1 | 16.0 | 15.6 | 12.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 66.8 | 20.7 | 28.3 | 28.1 | 26.8 | 38.3 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 90.0 | 58.7 | 68.6 | 65.7 | 68.6 | 78.8 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D translates → M answers | 90.0 | 74.9 | 82.6 | 81.0 | 82.5 | 84.0 |
| Qwen3-1.7B | zero-shot | 38.8 | 36.9 | 40.4 | 38.9 | 36.7 | 40.0 |
| Qwen3-1.7B | M-dia (mental health, dialect text) | 92.6 | 88.6 | 89.1 | 93.0 | 88.6 | 91.5 |
| Qwen3-1.7B | M-both (mental health, Standard + dialect) | 94.5 | 91.6 | 92.5 | 93.0 | 94.5 | 94.5 |
| Qwen3-1.7B | D (Vashantor only, no mental health) | 22.4 | 17.9 | 20.2 | 21.4 | 21.0 | 22.0 |
| Qwen3-1.7B | control→M (Vashantor Standard→Standard copy, then mental health) | 93.5 | 80.5 | 85.9 | 80.8 | 87.6 | 85.6 |
| Qwen3-1.7B | M re-run, raw dialect (pair for D translates → M) | 92.5 | 84.7 | 84.0 | 85.8 | 83.5 | 88.0 |
| Qwen3-1.7B | D translates → M answers | 92.5 | 84.6 | 86.6 | 84.1 | 88.1 | 90.1 |
| Qwen3.5-2B | zero-shot | 49.1 | 21.2 | 33.4 | 40.8 | 36.3 | 41.8 |
| Qwen3.5-2B | M-dia (mental health, dialect text) | 98.5 | 95.0 | 97.0 | 98.0 | 96.5 | 99.0 |
| Qwen3.5-2B | M-both (mental health, Standard + dialect) | 98.0 | 95.1 | 96.5 | 97.5 | 96.0 | 98.5 |
| Qwen3.5-2B | D (Vashantor only, no mental health) | 55.0 | 41.4 | 53.5 | 53.1 | 46.2 | 53.7 |
| Qwen3.5-2B | control→M (Vashantor Standard→Standard copy, then mental health) | 98.0 | 81.8 | 86.6 | 91.1 | 89.6 | 94.1 |
| Qwen3.5-2B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 85.3 | 91.6 | 92.0 | 90.6 | 94.0 |
| Qwen3.5-2B | D translates → M answers | 98.0 | 88.5 | 93.0 | 91.5 | 94.5 | 93.0 |
| sarvam-1 | zero-shot | 41.9 | 23.7 | 23.0 | 25.4 | 30.6 | 32.5 |
| sarvam-1 | M-dia (mental health, dialect text) | 82.5 | 91.1 | 93.0 | 95.0 | 93.5 | 96.0 |
| sarvam-1 | M-both (mental health, Standard + dialect) | 97.0 | 93.1 | 97.0 | 95.5 | 96.5 | 97.0 |
| sarvam-1 | D (Vashantor only, no mental health) | 36.1 | 28.5 | 31.1 | 26.2 | 26.9 | 26.5 |
| sarvam-1 | control→M (Vashantor Standard→Standard copy, then mental health) | 97.5 | 70.5 | 78.9 | 78.3 | 79.2 | 85.2 |
| sarvam-1 | M re-run, raw dialect (pair for D translates → M) | 97.0 | 70.8 | 75.9 | 76.6 | 75.3 | 85.8 |
| sarvam-1 | D translates → M answers | 97.0 | 85.1 | 91.2 | 90.7 | 89.6 | 91.6 |
| gemma-2-2b-it | zero-shot | 38.5 | 37.9 | 34.5 | 36.0 | 36.3 | 37.6 |
| gemma-2-2b-it | M-dia (mental health, dialect text) | 95.5 | 94.0 | 94.5 | 96.0 | 92.1 | 95.5 |
| gemma-2-2b-it | M-both (mental health, Standard + dialect) | 98.5 | 95.5 | 98.0 | 98.5 | 97.5 | 98.5 |
| gemma-2-2b-it | D (Vashantor only, no mental health) | 22.8 | 19.4 | 20.3 | 20.1 | 20.2 | 22.7 |
| gemma-2-2b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 75.8 | 57.9 | 66.6 | 65.3 | 64.7 | 68.5 |
| gemma-2-2b-it | M re-run, raw dialect (pair for D translates → M) | 97.5 | 86.0 | 89.5 | 93.0 | 89.1 | 93.0 |
| gemma-2-2b-it | D translates → M answers | 97.5 | 91.5 | 93.0 | 93.5 | 93.5 | 94.5 |
| Qwen2.5-3B-Instruct | zero-shot | 61.1 | 50.2 | 44.1 | 55.2 | 52.4 | 59.6 |
| Qwen2.5-3B-Instruct | M-dia (mental health, dialect text) | 96.5 | 92.6 | 97.0 | 94.1 | 94.5 | 96.5 |
| Qwen2.5-3B-Instruct | M-both (mental health, Standard + dialect) | 100.0 | 94.0 | 98.0 | 97.0 | 96.5 | 97.5 |
| Qwen2.5-3B-Instruct | D (Vashantor only, no mental health) | 65.7 | 57.5 | 57.2 | 63.5 | 60.4 | 66.8 |
| Qwen2.5-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 93.5 | 75.1 | 81.0 | 79.9 | 77.7 | 82.7 |
| Qwen2.5-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 95.0 | 71.8 | 82.9 | 82.1 | 84.0 | 89.2 |
| Qwen2.5-3B-Instruct | D translates → M answers | 95.0 | 82.7 | 87.2 | 86.6 | 90.1 | 91.5 |
| Llama-3.2-3B-Instruct | zero-shot | 41.1 | 30.7 | 29.8 | 34.2 | 36.5 | 37.4 |
| Llama-3.2-3B-Instruct | M-dia (mental health, dialect text) | 95.6 | 94.0 | 92.6 | 95.5 | 96.5 | 96.5 |
| Llama-3.2-3B-Instruct | M-both (mental health, Standard + dialect) | 97.5 | 95.0 | 96.5 | 95.5 | 95.0 | 97.0 |
| Llama-3.2-3B-Instruct | D (Vashantor only, no mental health) | 40.0 | 36.0 | 35.6 | 39.7 | 40.4 | 39.0 |
| Llama-3.2-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 79.5 | 90.5 | 94.0 | 93.5 | 94.5 |
| Llama-3.2-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 97.5 | 82.4 | 88.6 | 93.0 | 90.1 | 93.5 |
| Llama-3.2-3B-Instruct | D translates → M answers | 97.5 | 90.0 | 90.1 | 93.5 | 90.6 | 93.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | zero-shot | 23.9 | 21.1 | 22.1 | 21.7 | 21.1 | 21.4 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 85.0 | 87.2 | 90.1 | 91.1 | 89.2 | 92.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 95.0 | 93.6 | 95.5 | 97.0 | 95.5 | 96.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 16.5 | 16.7 | 16.5 | 16.7 | 16.7 | 16.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 95.0 | 74.6 | 83.2 | 81.1 | 82.8 | 88.0 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 96.5 | 71.0 | 84.3 | 82.8 | 85.5 | 90.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D translates → M answers | 96.5 | 78.5 | 86.7 | 82.4 | 82.7 | 86.6 |

## Condition and referral (macro-F1, Standard / dialect mean)

| model | system | condition | referral |
|---|---|---|---|
| Qwen3-0.6B | zero-shot | 15.0 / 15.3 | 7.7 / 9.2 |
| Qwen3-0.6B | M (mental health, Standard) | 54.0 / 42.4 | 70.3 / 53.5 |
| Qwen3-0.6B | M-dia (mental health, dialect text) | 43.0 / 43.4 | 59.0 / 55.8 |
| Qwen3-0.6B | M-both (mental health, Standard + dialect) | 51.1 / 48.5 | 63.5 / 61.0 |
| Qwen3-0.6B | D (Vashantor only, no mental health) | 8.0 / 8.4 | 8.8 / 8.5 |
| Qwen3-0.6B | D→M (Vashantor, then mental health on Standard) | 58.7 / 52.0 | 69.7 / 59.0 |
| Qwen3-0.6B | control→M (Vashantor Standard→Standard copy, then mental health) | 49.6 / 44.1 | 66.1 / 54.2 |
| Qwen3-0.6B | M re-run, raw dialect (pair for D translates → M) | 54.2 / 42.6 | 71.0 / 52.2 |
| Qwen3-0.6B | D translates → M answers | 54.2 / 47.4 | 71.0 / 63.7 |
| Qwen3.5-0.8B | zero-shot | 20.4 / 18.3 | 11.1 / 14.4 |
| Qwen3.5-0.8B | M-dia (mental health, dialect text) | 67.8 / 64.6 | 79.7 / 77.7 |
| Qwen3.5-0.8B | M-both (mental health, Standard + dialect) | 67.5 / 63.6 | 74.7 / 77.0 |
| Qwen3.5-0.8B | D (Vashantor only, no mental health) | 20.2 / 18.5 | 11.2 / 10.6 |
| Qwen3.5-0.8B | control→M (Vashantor Standard→Standard copy, then mental health) | 53.0 / 44.2 | 65.3 / 55.1 |
| Qwen3.5-0.8B | M re-run, raw dialect (pair for D translates → M) | 72.4 / 59.0 | 83.0 / 71.1 |
| Qwen3.5-0.8B | D translates → M answers | 72.4 / 62.4 | 83.0 / 78.1 |
| TigerLLM-1B-it | zero-shot | 21.4 / 17.3 | 15.1 / 11.8 |
| TigerLLM-1B-it | M (mental health, Standard) | 77.7 / 63.7 | 73.0 / 60.1 |
| TigerLLM-1B-it | M-dia (mental health, dialect text) | 72.5 / 68.9 | 62.8 / 64.9 |
| TigerLLM-1B-it | M-both (mental health, Standard + dialect) | 76.4 / 67.6 | 66.2 / 65.5 |
| TigerLLM-1B-it | D (Vashantor only, no mental health) | 20.9 / 19.8 | 5.6 / 7.2 |
| TigerLLM-1B-it | D→M (Vashantor, then mental health on Standard) | 78.1 / 68.1 | 78.5 / 71.7 |
| TigerLLM-1B-it | control→M (Vashantor Standard→Standard copy, then mental health) | 74.0 / 63.1 | 77.2 / 64.6 |
| TigerLLM-1B-it | M re-run, raw dialect (pair for D translates → M) | 77.7 / 63.7 | 73.0 / 60.1 |
| TigerLLM-1B-it | D translates → M answers | 77.7 / 64.8 | 73.0 / 63.0 |
| gemma-3-1b-it | zero-shot | 56.1 / 43.6 | 30.2 / 22.7 |
| gemma-3-1b-it | M (mental health, Standard) | 75.4 / 58.8 | 83.6 / 60.2 |
| gemma-3-1b-it | M-dia (mental health, dialect text) | 68.9 / 65.4 | 63.4 / 65.8 |
| gemma-3-1b-it | M-both (mental health, Standard + dialect) | 73.6 / 67.3 | 69.4 / 66.9 |
| gemma-3-1b-it | D (Vashantor only, no mental health) | 8.9 / 8.9 | 18.9 / 14.6 |
| gemma-3-1b-it | D→M (Vashantor, then mental health on Standard) | 78.4 / 68.4 | 85.7 / 74.4 |
| gemma-3-1b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 71.4 / 59.5 | 76.1 / 56.9 |
| gemma-3-1b-it | M re-run, raw dialect (pair for D translates → M) | 75.4 / 58.8 | 83.6 / 60.2 |
| gemma-3-1b-it | D translates → M answers | 75.4 / 62.1 | 83.6 / 63.5 |
| BanglaLLama-3.2-1b-instruct-merged | zero-shot | 8.0 / 8.0 | 7.5 / 8.6 |
| BanglaLLama-3.2-1b-instruct-merged | M-dia (mental health, dialect text) | 55.9 / 51.0 | 69.3 / 67.7 |
| BanglaLLama-3.2-1b-instruct-merged | M-both (mental health, Standard + dialect) | 67.4 / 60.1 | 67.1 / 63.8 |
| BanglaLLama-3.2-1b-instruct-merged | D (Vashantor only, no mental health) | 8.0 / 8.0 | 5.6 / 5.6 |
| BanglaLLama-3.2-1b-instruct-merged | control→M (Vashantor Standard→Standard copy, then mental health) | 59.3 / 51.9 | 67.1 / 65.0 |
| BanglaLLama-3.2-1b-instruct-merged | M re-run, raw dialect (pair for D translates → M) | 64.7 / 56.2 | 77.4 / 63.7 |
| BanglaLLama-3.2-1b-instruct-merged | D translates → M answers | 64.7 / 56.5 | 77.4 / 69.0 |
| Llama-3.2-1B-Instruct | zero-shot | 8.0 / 8.0 | 10.0 / 13.5 |
| Llama-3.2-1B-Instruct | M-dia (mental health, dialect text) | 57.0 / 52.9 | 64.0 / 61.8 |
| Llama-3.2-1B-Instruct | M-both (mental health, Standard + dialect) | 61.2 / 56.3 | 64.7 / 63.7 |
| Llama-3.2-1B-Instruct | D (Vashantor only, no mental health) | 8.0 / 8.0 | 10.0 / 10.0 |
| Llama-3.2-1B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 57.0 / 47.3 | 75.5 / 57.1 |
| Llama-3.2-1B-Instruct | M re-run, raw dialect (pair for D translates → M) | 62.7 / 54.2 | 78.2 / 62.8 |
| Llama-3.2-1B-Instruct | D translates → M answers | 62.7 / 55.2 | 78.2 / 60.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | zero-shot | 12.1 / 8.8 | 7.0 / 6.0 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 38.0 / 42.2 | 37.9 / 50.7 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 57.4 / 55.3 | 56.5 / 51.4 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 13.1 / 10.9 | 5.5 / 10.4 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 19.5 / 13.3 | 34.9 / 15.2 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 62.5 / 54.5 | 66.7 / 49.3 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D translates → M answers | 62.5 / 56.4 | 66.7 / 59.4 |
| Qwen3-1.7B | zero-shot | 28.1 / 22.4 | 20.8 / 21.9 |
| Qwen3-1.7B | M-dia (mental health, dialect text) | 71.0 / 67.7 | 63.0 / 63.0 |
| Qwen3-1.7B | M-both (mental health, Standard + dialect) | 74.4 / 72.0 | 67.2 / 63.8 |
| Qwen3-1.7B | D (Vashantor only, no mental health) | 17.9 / 18.2 | 12.2 / 11.2 |
| Qwen3-1.7B | control→M (Vashantor Standard→Standard copy, then mental health) | 72.0 / 67.6 | 70.8 / 59.4 |
| Qwen3-1.7B | M re-run, raw dialect (pair for D translates → M) | 70.2 / 64.6 | 68.7 / 55.1 |
| Qwen3-1.7B | D translates → M answers | 70.2 / 65.6 | 68.7 / 61.0 |
| Qwen3.5-2B | zero-shot | 27.2 / 24.4 | 27.5 / 22.5 |
| Qwen3.5-2B | M-dia (mental health, dialect text) | 74.6 / 71.4 | 73.8 / 73.2 |
| Qwen3.5-2B | M-both (mental health, Standard + dialect) | 77.9 / 74.1 | 84.7 / 81.8 |
| Qwen3.5-2B | D (Vashantor only, no mental health) | 39.0 / 34.0 | 23.9 / 22.8 |
| Qwen3.5-2B | control→M (Vashantor Standard→Standard copy, then mental health) | 78.6 / 66.4 | 86.0 / 71.1 |
| Qwen3.5-2B | M re-run, raw dialect (pair for D translates → M) | 73.9 / 67.1 | 87.4 / 75.2 |
| Qwen3.5-2B | D translates → M answers | 73.9 / 69.2 | 87.4 / 82.7 |
| sarvam-1 | zero-shot | 24.2 / 18.0 | 12.8 / 13.9 |
| sarvam-1 | M-dia (mental health, dialect text) | 69.9 / 67.0 | 71.0 / 80.8 |
| sarvam-1 | M-both (mental health, Standard + dialect) | 73.6 / 66.7 | 85.2 / 80.7 |
| sarvam-1 | D (Vashantor only, no mental health) | 20.1 / 16.5 | 13.9 / 13.0 |
| sarvam-1 | control→M (Vashantor Standard→Standard copy, then mental health) | 78.0 / 61.3 | 84.0 / 60.2 |
| sarvam-1 | M re-run, raw dialect (pair for D translates → M) | 78.9 / 61.7 | 86.6 / 66.0 |
| sarvam-1 | D translates → M answers | 78.9 / 65.1 | 86.6 / 77.1 |
| gemma-2-2b-it | zero-shot | 30.2 / 21.5 | 37.7 / 32.9 |
| gemma-2-2b-it | M-dia (mental health, dialect text) | 78.4 / 76.7 | 72.1 / 72.1 |
| gemma-2-2b-it | M-both (mental health, Standard + dialect) | 79.2 / 74.9 | 82.6 / 80.8 |
| gemma-2-2b-it | D (Vashantor only, no mental health) | 15.3 / 13.6 | 27.2 / 25.4 |
| gemma-2-2b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 37.8 / 30.6 | 48.7 / 41.9 |
| gemma-2-2b-it | M re-run, raw dialect (pair for D translates → M) | 76.3 / 66.0 | 88.9 / 72.3 |
| gemma-2-2b-it | D translates → M answers | 76.3 / 69.0 | 88.9 / 81.5 |
| Qwen2.5-3B-Instruct | zero-shot | 33.3 / 29.1 | 21.3 / 20.3 |
| Qwen2.5-3B-Instruct | M-dia (mental health, dialect text) | 73.4 / 68.8 | 66.8 / 66.3 |
| Qwen2.5-3B-Instruct | M-both (mental health, Standard + dialect) | 73.8 / 71.1 | 73.8 / 70.1 |
| Qwen2.5-3B-Instruct | D (Vashantor only, no mental health) | 35.5 / 27.9 | 40.5 / 38.3 |
| Qwen2.5-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 69.4 / 62.2 | 63.2 / 55.2 |
| Qwen2.5-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 74.6 / 63.4 | 69.9 / 60.2 |
| Qwen2.5-3B-Instruct | D translates → M answers | 74.6 / 64.1 | 69.9 / 62.0 |
| Llama-3.2-3B-Instruct | zero-shot | 39.7 / 30.8 | 9.6 / 12.1 |
| Llama-3.2-3B-Instruct | M-dia (mental health, dialect text) | 77.0 / 73.6 | 74.9 / 71.3 |
| Llama-3.2-3B-Instruct | M-both (mental health, Standard + dialect) | 78.1 / 75.3 | 87.4 / 83.3 |
| Llama-3.2-3B-Instruct | D (Vashantor only, no mental health) | 32.9 / 30.7 | 11.6 / 12.3 |
| Llama-3.2-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 73.2 / 67.3 | 84.3 / 76.3 |
| Llama-3.2-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 75.0 / 69.2 | 83.4 / 72.3 |
| Llama-3.2-3B-Instruct | D translates → M answers | 75.0 / 68.1 | 83.4 / 70.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | zero-shot | 8.0 / 8.0 | 5.5 / 5.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 45.0 / 44.6 | 52.8 / 55.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 55.6 / 53.3 | 69.8 / 69.3 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 8.0 / 8.0 | 5.8 / 5.8 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 56.2 / 49.1 | 75.4 / 58.6 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 66.4 / 56.6 | 77.4 / 59.8 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D translates → M answers | 66.4 / 59.2 | 77.4 / 60.6 |

## Across models: what predicts the dialect gap?

| model | params | tokenizer dialect/Std tokens | M-LoRA gap (F1) | high-risk recall drop |
|---|---|---|---|---|
| TigerLLM-1B-it | 1.00B | – | +9.4 | +5.4 |
| Qwen3-0.6B | 0.60B | – | +13.2 | +29.0 |
| gemma-3-1b-it | 1.00B | – | +15.6 | +13.7 |

| dialect | draft distance: chrF++ vs Standard seed (lower = farther) | mean M-LoRA F1 across models | models where it is the worst dialect |
|---|---|---|---|
| Chittagonian | 41.1 | 75.9 | 2 / 3 |
| Sylheti | 52.4 | 83.5 | 0 / 3 |
| Noakhailla | 54.5 | 81.8 | 0 / 3 |
| Barishali | 55.0 | 82.5 | 1 / 3 |
| Mymensinghia | 65.2 | 86.2 | 0 / 3 |

Spearman across the 5 dialects: draft distance vs mean M-LoRA F1 ρ = 0.70 (p = 0.188; n = 5, indicative only).
