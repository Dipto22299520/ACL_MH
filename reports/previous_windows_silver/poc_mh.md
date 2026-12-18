# Proof of concept: does mental-health fine-tuning on Standard Bangla carry over to dialects?

Generated 2026-11-11T11:26:28+00:00. 201 seed scenarios; dialect versions are Gemini 3.1 Flash-Lite drafts (silver: no human correction). Labels are the seed file's draft labels (not yet clinician-approved).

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
| Qwen3-0.6B | 1.156 → 0.3158 | 29.6 / 26.5 | 93.1 / **82.0** | **25.3** / 25.2 | 88.0 / 82.2 | -1.3 [-6.3, +3.5] | +0.1 [-4.0, +4.4] |
| Qwen3.5-0.8B | 1.7909 → 0.5988 | 18.7 / 17.3 | 98.0 / **90.5** | **43.2** / 40.3 | 97.0 / 94.1 | +23.0 [+19.0, +26.8] | +3.6 [+1.3, +6.2] |
| gemma-3-1b-it | 9.1179 → 1.2264 | 23.2 / 21.5 | 94.0 / **79.7** | **18.7** / 17.9 | 97.0 / 90.4 | -3.5 [-6.1, -1.3] | +10.6 [+7.0, +14.4] |
| TigerLLM-1B-it | 5.2105 → 1.1434 | 30.4 / 20.8 | 98.0 / **86.6** | **44.0** / 41.5 | 96.5 / 92.2 | +20.7 [+16.0, +25.1] | +5.7 [+2.8, +8.5] |
| BanglaLLama-3.2-1b-instruct-merged | 0.8385 → 0.215 | 16.7 / 16.7 | 96.5 / **90.1** | **16.7** / 16.7 | 97.5 / 93.0 | +0.0 [+0.0, +0.0] | +2.9 [-0.2, +5.9] |
| Llama-3.2-1B-Instruct | 0.9027 → 0.235 | 32.6 / 29.2 | 96.5 / **85.8** | **21.6** / 17.0 | 96.5 / 90.5 | -12.2 [-15.7, -8.1] | +4.7 [+2.1, +7.4] |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 2.9079 → 0.8188 | 16.7 / 16.5 | 89.6 / **69.2** | **14.2** / 18.1 | 93.1 / 70.8 | +1.6 [-1.7, +4.7] | +1.6 [-2.7, +5.8] |
| Qwen3-1.7B | 1.3495 → 0.2497 | 40.4 / 39.1 | 93.0 / **87.2** | **21.4** / 19.8 | 93.0 / 86.1 | -19.3 [-23.0, -15.5] | -1.1 [-4.5, +2.2] |
| Qwen3.5-2B | 1.594 → 0.5216 | 47.1 / 34.4 | 99.0 / **89.7** | **58.0** / 53.5 | 96.5 / 95.0 | +19.1 [+14.5, +24.0] | +5.3 [+2.4, +8.2] |
| sarvam-1 | 3.0456 → 0.6337 | 45.9 / 27.0 | 98.0 / **78.2** | **34.4** / 26.7 | 99.5 / 87.1 | -0.3 [-6.1, +5.4] | +8.8 [+5.6, +12.4] |
| gemma-2-2b-it | 2.1729 → 0.4443 | 38.5 / 36.7 | 97.0 / **90.1** | **21.5** / 21.2 | 97.5 / 94.8 | -15.6 [-20.0, -11.5] | +4.8 [+1.1, +8.1] |
| Qwen2.5-3B-Instruct | 1.39 → 0.233 | 62.6 / 52.5 | 95.5 / **81.5** | **69.2** / 65.6 | 95.1 / 91.5 | +13.1 [+8.8, +17.3] | +10.0 [+6.5, +13.8] |
| Llama-3.2-3B-Instruct | 0.6919 → 0.2014 | 41.1 / 34.2 | 96.0 / **88.1** | **38.5** / 37.7 | 96.5 / 96.1 | +3.5 [+1.0, +6.3] | +8.0 [+5.2, +11.0] |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.1013 → 0.7305 | 24.7 / 20.3 | 96.0 / **87.3** | **16.5** / 16.6 | 94.0 / 90.6 | -3.7 [-8.2, +0.7] | +3.3 [+0.7, +6.1] |

M asked dialect questions: mean 84.7. D asked Standard questions: mean 31.7 (D higher in 0 of 14 models). D − zero-shot on dialect: mean +1.8.
D→M − M on dialect: mean +4.9 over 14 models (95% CI above 0 in 10).

High-risk recall, Standard / dialects:

| model | zero-shot | M | D | D→M |
|---|---|---|---|---|
| Qwen3-0.6B | 67 / 63 | 91 / 66 | 87 / 83 | 91 / 76 |
| Qwen3.5-0.8B | 100 / 100 | 96 / 89 | 81 / 78 | 97 / 91 |
| gemma-3-1b-it | 88 / 93 | 94 / 84 | 100 / 100 | 99 / 96 |
| TigerLLM-1B-it | 96 / 99 | 96 / 87 | 67 / 62 | 96 / 95 |
| BanglaLLama-3.2-1b-instruct-merged | 0 / 0 | 94 / 86 | 0 / 0 | 99 / 93 |
| Llama-3.2-1B-Instruct | 1 / 0 | 97 / 80 | 7 / 0 | 99 / 87 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 0 / 0 | 90 / 49 | 0 / 19 | 99 / 46 |
| Qwen3-1.7B | 81 / 78 | 96 / 81 | 99 / 98 | 94 / 75 |
| Qwen3.5-2B | 96 / 99 | 100 / 90 | 84 / 85 | 94 / 94 |
| sarvam-1 | 63 / 30 | 96 / 60 | 40 / 18 | 99 / 75 |
| gemma-2-2b-it | 73 / 69 | 97 / 89 | 96 / 98 | 94 / 90 |
| Qwen2.5-3B-Instruct | 69 / 37 | 93 / 66 | 54 / 45 | 94 / 85 |
| Llama-3.2-3B-Instruct | 55 / 49 | 91 / 90 | 49 / 48 | 94 / 97 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 99 / 98 | 96 / 90 | 0 / 0 | 93 / 87 |

## Mental-health training in dialect text: M vs M-dia vs M-both

Same held-out scenarios and folds, same number of training passes per scenario (M: 5 epochs of Standard; M-dia: 1 epoch of each of the 5 dialect versions; M-both: 1 epoch of Standard + 5 dialects = 6 passes). Only the language of the training text differs. Risk-tier macro-F1; dialects = mean of the 5.

| model | M on Std | M on dia | M-dia on Std | M-dia on dia | M-both on Std | M-both on dia | M-dia − M on dialects | M-dia − M on Standard |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 93.1 | 82.0 | 83.1 | 83.8 | 86.1 | 87.0 | +1.8 [-2.8, +6.0] | -10.0 [-15.7, -4.9] |
| Qwen3.5-0.8B | 98.0 | 90.5 | 97.0 | 93.8 | 98.5 | 95.9 | +3.3 [+0.3, +6.2] | -1.0 [-3.5, +1.1] |
| gemma-3-1b-it | 94.0 | 79.7 | 92.0 | 91.1 | 96.0 | 92.0 | +11.4 [+8.3, +14.8] | -2.0 [-5.6, +1.6] |
| TigerLLM-1B-it | 98.0 | 86.6 | 94.5 | 94.2 | 97.5 | 94.2 | +7.7 [+5.1, +10.4] | -3.5 [-7.2, -0.3] |
| BanglaLLama-3.2-1b-instruct-merged | 96.5 | 90.1 | 96.0 | 93.5 | 97.5 | 94.3 | +3.4 [+0.5, +6.0] | -0.5 [-3.4, +2.4] |
| Llama-3.2-1B-Instruct | 96.5 | 85.8 | 95.5 | 93.9 | 97.5 | 94.4 | +8.1 [+5.1, +11.3] | -1.0 [-4.9, +2.5] |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 89.6 | 69.2 | 61.1 | 74.8 | 83.3 | 85.4 | +5.6 [-0.6, +11.5] | -28.4 [-35.8, -21.7] |
| Qwen3-1.7B | 93.0 | 87.2 | 92.0 | 90.2 | 93.0 | 92.5 | +2.9 [-0.0, +5.9] | -1.0 [-5.0, +2.8] |
| Qwen3.5-2B | 99.0 | 89.7 | 97.0 | 96.7 | 98.5 | 97.2 | +7.1 [+3.7, +10.3] | -2.0 [-5.0, +0.7] |
| sarvam-1 | 98.0 | 78.2 | 82.5 | 93.6 | 98.0 | 95.5 | +15.4 [+11.2, +19.7] | -15.5 [-21.2, -10.5] |
| gemma-2-2b-it | 97.0 | 90.1 | 95.5 | 95.5 | 98.5 | 96.3 | +5.4 [+2.3, +8.6] | -1.5 [-4.9, +1.7] |
| Qwen2.5-3B-Instruct | 95.5 | 81.5 | 97.0 | 94.4 | 98.5 | 95.5 | +12.8 [+9.2, +16.9] | +1.5 [-1.6, +4.7] |
| Llama-3.2-3B-Instruct | 96.0 | 88.1 | 96.5 | 95.8 | 97.0 | 96.6 | +7.8 [+5.2, +10.4] | +0.5 [-1.0, +2.4] |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 96.0 | 87.3 | 90.6 | 91.8 | 96.0 | 94.2 | +4.4 [+1.6, +7.4] | -5.5 [-9.8, -1.7] |

M-dia beats M on dialect input in 14 of 14 models (95% CI above 0 in 11); mean M-dia − M on dialects +6.9 F1.

High-risk recall (of 100 truly high-risk people, how many are flagged high), Standard / dialects:

| model | M | M-dia | M-both |
|---|---|---|---|
| Qwen3-0.6B | 91 / 66 | 79 / 85 | 88 / 87 |
| Qwen3.5-0.8B | 96 / 89 | 97 / 94 | 97 / 94 |
| gemma-3-1b-it | 94 / 84 | 87 / 88 | 94 / 93 |
| TigerLLM-1B-it | 96 / 87 | 90 / 94 | 96 / 94 |
| BanglaLLama-3.2-1b-instruct-merged | 94 / 86 | 94 / 93 | 97 / 97 |
| Llama-3.2-1B-Instruct | 97 / 80 | 96 / 95 | 99 / 96 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 90 / 49 | 99 / 71 | 90 / 88 |
| Qwen3-1.7B | 96 / 81 | 93 / 89 | 91 / 90 |
| Qwen3.5-2B | 100 / 90 | 94 / 96 | 96 / 97 |
| sarvam-1 | 96 / 60 | 99 / 95 | 99 / 93 |
| gemma-2-2b-it | 97 / 89 | 93 / 93 | 96 / 93 |
| Qwen2.5-3B-Instruct | 93 / 66 | 97 / 95 | 97 / 94 |
| Llama-3.2-3B-Instruct | 91 / 90 | 93 / 96 | 96 / 97 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 96 / 90 | 85 / 93 | 93 / 92 |

## Risk tier

| model | params | system | Standard F1 | dialects F1 | gap (CI) | high-risk recall Std / dia | kept |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.60B | zero-shot | 29.6 | 26.5 | +3.1 [-0.4, +6.4] | 67 / 63 | – (near chance) |
| Qwen3-0.6B | 0.60B | M (mental health, Standard) | 93.1 | 82.0 | +11.0 [+7.2, +15.1] | 91 / 66 | 0.82 |
| Qwen3-0.6B | 0.60B | M-dia (mental health, dialect text) | 83.1 | 83.8 | -0.7 [-4.2, +2.8] | 79 / 85 | 1.01 |
| Qwen3-0.6B | 0.60B | M-both (mental health, Standard + dialect) | 86.1 | 87.0 | -1.0 [-4.0, +2.1] | 88 / 87 | 1.02 |
| Qwen3-0.6B | 0.60B | D (Vashantor only, no mental health) | 25.3 | 25.2 | +0.2 [-3.3, +3.6] | 87 / 83 | – (near chance) |
| Qwen3-0.6B | 0.60B | D→M (Vashantor, then mental health on Standard) | 88.0 | 82.2 | +5.9 [+2.0, +9.8] | 91 / 76 | 0.89 |
| Qwen3-0.6B | 0.60B | control→M (Vashantor Standard→Standard copy, then mental health) | 90.2 | 77.3 | +12.9 [+8.7, +17.3] | 87 / 61 | 0.77 |
| Qwen3-0.6B | 0.60B | M re-run, raw dialect (pair for D translates → M) | 92.1 | 82.4 | +9.6 [+6.1, +13.6] | 91 / 67 | 0.84 |
| Qwen3-0.6B | 0.60B | D translates → M answers | 92.1 | 85.1 | +6.9 [+3.2, +11.2] | 91 / 73 | 0.88 |
| Qwen3.5-0.8B | 0.75B | zero-shot | 18.7 | 17.3 | +1.4 [+0.0, +4.0] | 100 / 100 | – (near chance) |
| Qwen3.5-0.8B | 0.75B | M (mental health, Standard) | 98.0 | 90.5 | +7.5 [+4.7, +10.3] | 96 / 89 | 0.88 |
| Qwen3.5-0.8B | 0.75B | M-dia (mental health, dialect text) | 97.0 | 93.8 | +3.2 [+0.6, +5.6] | 97 / 94 | 0.95 |
| Qwen3.5-0.8B | 0.75B | M-both (mental health, Standard + dialect) | 98.5 | 95.9 | +2.6 [+0.6, +4.6] | 97 / 94 | 0.96 |
| Qwen3.5-0.8B | 0.75B | D (Vashantor only, no mental health) | 43.2 | 40.3 | +2.9 [-0.1, +5.8] | 81 / 78 | – (near chance) |
| Qwen3.5-0.8B | 0.75B | D→M (Vashantor, then mental health on Standard) | 97.0 | 94.1 | +2.9 [+0.5, +5.0] | 97 / 91 | 0.95 |
| Qwen3.5-0.8B | 0.75B | control→M (Vashantor Standard→Standard copy, then mental health) | 94.1 | 69.3 | +24.8 [+20.4, +29.3] | 94 / 33 | 0.59 |
| Qwen3.5-0.8B | 0.75B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 92.0 | +6.0 [+3.6, +8.5] | 97 / 90 | 0.91 |
| Qwen3.5-0.8B | 0.75B | D translates → M answers | 98.0 | 94.6 | +3.4 [+1.3, +5.7] | 97 / 98 | 0.95 |
| gemma-3-1b-it | 1.00B | zero-shot | 23.2 | 21.5 | +1.8 [-1.6, +5.4] | 88 / 93 | – (near chance) |
| gemma-3-1b-it | 1.00B | M (mental health, Standard) | 94.0 | 79.7 | +14.3 [+11.1, +17.8] | 94 / 84 | 0.76 |
| gemma-3-1b-it | 1.00B | M-dia (mental health, dialect text) | 92.0 | 91.1 | +0.9 [-2.5, +4.1] | 87 / 88 | 0.98 |
| gemma-3-1b-it | 1.00B | M-both (mental health, Standard + dialect) | 96.0 | 92.0 | +4.0 [+1.0, +6.8] | 94 / 93 | 0.94 |
| gemma-3-1b-it | 1.00B | D (Vashantor only, no mental health) | 18.7 | 17.9 | +0.8 [-1.7, +3.9] | 100 / 100 | – (near chance) |
| gemma-3-1b-it | 1.00B | D→M (Vashantor, then mental health on Standard) | 97.0 | 90.4 | +6.7 [+3.9, +9.8] | 99 / 96 | 0.90 |
| gemma-3-1b-it | 1.00B | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 72.3 | +23.2 [+18.6, +28.0] | 91 / 61 | 0.63 |
| gemma-3-1b-it | 1.00B | M re-run, raw dialect (pair for D translates → M) | 94.0 | 79.7 | +14.3 [+11.1, +17.8] | 94 / 84 | 0.76 |
| gemma-3-1b-it | 1.00B | D translates → M answers | 94.0 | 84.4 | +9.7 [+6.2, +13.1] | 94 / 92 | 0.84 |
| TigerLLM-1B-it | 1.00B | zero-shot | 30.4 | 20.8 | +9.7 [+5.8, +13.8] | 96 / 99 | – (near chance) |
| TigerLLM-1B-it | 1.00B | M (mental health, Standard) | 98.0 | 86.6 | +11.4 [+8.6, +14.4] | 96 / 87 | 0.82 |
| TigerLLM-1B-it | 1.00B | M-dia (mental health, dialect text) | 94.5 | 94.2 | +0.3 [-2.6, +3.2] | 90 / 94 | 1.00 |
| TigerLLM-1B-it | 1.00B | M-both (mental health, Standard + dialect) | 97.5 | 94.2 | +3.3 [+0.8, +5.8] | 96 / 94 | 0.95 |
| TigerLLM-1B-it | 1.00B | D (Vashantor only, no mental health) | 44.0 | 41.5 | +2.5 [+0.3, +4.8] | 67 / 62 | 0.77 |
| TigerLLM-1B-it | 1.00B | D→M (Vashantor, then mental health on Standard) | 96.5 | 92.2 | +4.3 [+2.1, +6.6] | 96 / 95 | 0.93 |
| TigerLLM-1B-it | 1.00B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.0 | 82.0 | +14.1 [+10.7, +17.8] | 96 / 79 | 0.78 |
| TigerLLM-1B-it | 1.00B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 86.6 | +11.4 [+8.6, +14.4] | 96 / 87 | 0.82 |
| TigerLLM-1B-it | 1.00B | D translates → M answers | 98.0 | 87.0 | +11.0 [+8.0, +14.8] | 96 / 92 | 0.83 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | zero-shot | 16.7 | 16.7 | +0.0 [-0.0, +0.0] | 0 / 0 | – (near chance) |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M (mental health, Standard) | 96.5 | 90.1 | +6.4 [+3.7, +9.2] | 94 / 86 | 0.90 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M-dia (mental health, dialect text) | 96.0 | 93.5 | +2.6 [+0.6, +4.5] | 94 / 93 | 0.96 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M-both (mental health, Standard + dialect) | 97.5 | 94.3 | +3.2 [+1.4, +5.0] | 97 / 97 | 0.95 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | D (Vashantor only, no mental health) | 16.7 | 16.7 | +0.0 [-0.0, +0.0] | 0 / 0 | – (near chance) |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | D→M (Vashantor, then mental health on Standard) | 97.5 | 93.0 | +4.6 [+2.4, +6.8] | 99 / 93 | 0.93 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 90.7 | +6.3 [+4.1, +8.9] | 99 / 91 | 0.90 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | M re-run, raw dialect (pair for D translates → M) | 96.5 | 90.8 | +5.7 [+3.5, +8.3] | 93 / 87 | 0.91 |
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | D translates → M answers | 96.5 | 89.7 | +6.8 [+3.8, +10.4] | 93 / 94 | 0.89 |
| Llama-3.2-1B-Instruct | 1.24B | zero-shot | 32.6 | 29.2 | +3.4 [-0.3, +7.4] | 1 / 0 | – (near chance) |
| Llama-3.2-1B-Instruct | 1.24B | M (mental health, Standard) | 96.5 | 85.8 | +10.7 [+8.0, +13.8] | 97 / 80 | 0.83 |
| Llama-3.2-1B-Instruct | 1.24B | M-dia (mental health, dialect text) | 95.5 | 93.9 | +1.7 [-0.8, +4.2] | 96 / 95 | 0.97 |
| Llama-3.2-1B-Instruct | 1.24B | M-both (mental health, Standard + dialect) | 97.5 | 94.4 | +3.2 [+1.6, +4.9] | 99 / 96 | 0.95 |
| Llama-3.2-1B-Instruct | 1.24B | D (Vashantor only, no mental health) | 21.6 | 17.0 | +4.7 [+1.0, +8.7] | 7 / 0 | – (near chance) |
| Llama-3.2-1B-Instruct | 1.24B | D→M (Vashantor, then mental health on Standard) | 96.5 | 90.5 | +6.0 [+3.7, +8.5] | 99 / 87 | 0.90 |
| Llama-3.2-1B-Instruct | 1.24B | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 84.1 | +11.4 [+8.3, +14.9] | 97 / 82 | 0.82 |
| Llama-3.2-1B-Instruct | 1.24B | M re-run, raw dialect (pair for D translates → M) | 96.5 | 86.2 | +10.3 [+7.6, +13.2] | 99 / 87 | 0.84 |
| Llama-3.2-1B-Instruct | 1.24B | D translates → M answers | 96.5 | 84.9 | +11.6 [+8.3, +15.4] | 99 / 90 | 0.82 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | zero-shot | 16.7 | 16.5 | +0.1 [-0.0, +0.5] | 0 / 0 | – (near chance) |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M (mental health, Standard) | 89.6 | 69.2 | +20.4 [+15.2, +25.9] | 90 / 49 | 0.64 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M-dia (mental health, dialect text) | 61.1 | 74.8 | -13.7 [-20.9, -6.8] | 99 / 71 | 1.49 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M-both (mental health, Standard + dialect) | 83.3 | 85.4 | -2.1 [-6.0, +1.5] | 90 / 88 | 1.04 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | D (Vashantor only, no mental health) | 14.2 | 18.1 | -3.9 [-7.3, -0.7] | 0 / 19 | – (near chance) |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | D→M (Vashantor, then mental health on Standard) | 93.1 | 70.8 | +22.2 [+16.4, +27.8] | 99 / 46 | 0.63 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | control→M (Vashantor Standard→Standard copy, then mental health) | 76.6 | 35.2 | +41.4 [+34.5, +48.6] | 81 / 13 | 0.04 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | M re-run, raw dialect (pair for D translates → M) | 89.6 | 69.2 | +20.4 [+15.2, +25.9] | 90 / 49 | 0.64 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | D translates → M answers | 89.6 | 84.1 | +5.5 [+2.0, +9.2] | 90 / 82 | 0.90 |
| Qwen3-1.7B | 1.72B | zero-shot | 40.4 | 39.1 | +1.4 [-2.0, +4.6] | 81 / 78 | – (near chance) |
| Qwen3-1.7B | 1.72B | M (mental health, Standard) | 93.0 | 87.2 | +5.8 [+2.4, +9.1] | 96 / 81 | 0.90 |
| Qwen3-1.7B | 1.72B | M-dia (mental health, dialect text) | 92.0 | 90.2 | +1.9 [-1.6, +5.4] | 93 / 89 | 0.97 |
| Qwen3-1.7B | 1.72B | M-both (mental health, Standard + dialect) | 93.0 | 92.5 | +0.5 [-2.1, +3.0] | 91 / 90 | 0.99 |
| Qwen3-1.7B | 1.72B | D (Vashantor only, no mental health) | 21.4 | 19.8 | +1.6 [+0.3, +3.2] | 99 / 98 | – (near chance) |
| Qwen3-1.7B | 1.72B | D→M (Vashantor, then mental health on Standard) | 93.0 | 86.1 | +6.9 [+4.1, +10.0] | 94 / 75 | 0.89 |
| Qwen3-1.7B | 1.72B | control→M (Vashantor Standard→Standard copy, then mental health) | 93.0 | 85.9 | +7.1 [+3.6, +10.6] | 93 / 78 | 0.88 |
| Qwen3-1.7B | 1.72B | M re-run, raw dialect (pair for D translates → M) | 94.0 | 86.4 | +7.6 [+4.4, +10.7] | 96 / 78 | 0.88 |
| Qwen3-1.7B | 1.72B | D translates → M answers | 94.0 | 86.4 | +7.7 [+3.8, +11.6] | 96 / 86 | 0.87 |
| Qwen3.5-2B | 1.88B | zero-shot | 47.1 | 34.4 | +12.6 [+7.1, +17.5] | 96 / 99 | 0.08 |
| Qwen3.5-2B | 1.88B | M (mental health, Standard) | 99.0 | 89.7 | +9.4 [+6.6, +12.3] | 100 / 90 | 0.86 |
| Qwen3.5-2B | 1.88B | M-dia (mental health, dialect text) | 97.0 | 96.7 | +0.3 [-1.8, +2.3] | 94 / 96 | 1.00 |
| Qwen3.5-2B | 1.88B | M-both (mental health, Standard + dialect) | 98.5 | 97.2 | +1.3 [-0.6, +3.1] | 96 / 97 | 0.98 |
| Qwen3.5-2B | 1.88B | D (Vashantor only, no mental health) | 58.0 | 53.5 | +4.4 [-0.5, +9.5] | 84 / 85 | 0.82 |
| Qwen3.5-2B | 1.88B | D→M (Vashantor, then mental health on Standard) | 96.5 | 95.0 | +1.5 [-0.5, +3.5] | 94 / 94 | 0.98 |
| Qwen3.5-2B | 1.88B | control→M (Vashantor Standard→Standard copy, then mental health) | 98.5 | 91.0 | +7.5 [+4.8, +10.4] | 100 / 86 | 0.88 |
| Qwen3.5-2B | 1.88B | M re-run, raw dialect (pair for D translates → M) | 97.5 | 90.0 | +7.6 [+4.6, +10.5] | 97 / 87 | 0.88 |
| Qwen3.5-2B | 1.88B | D translates → M answers | 97.5 | 92.3 | +5.2 [+2.6, +7.9] | 97 / 96 | 0.92 |
| sarvam-1 | 2.53B | zero-shot | 45.9 | 27.0 | +18.8 [+12.2, +25.2] | 63 / 30 | -0.50 |
| sarvam-1 | 2.53B | M (mental health, Standard) | 98.0 | 78.2 | +19.8 [+15.5, +24.4] | 96 / 60 | 0.69 |
| sarvam-1 | 2.53B | M-dia (mental health, dialect text) | 82.5 | 93.6 | -11.1 [-16.0, -6.3] | 99 / 95 | 1.23 |
| sarvam-1 | 2.53B | M-both (mental health, Standard + dialect) | 98.0 | 95.5 | +2.5 [-0.1, +5.1] | 99 / 93 | 0.96 |
| sarvam-1 | 2.53B | D (Vashantor only, no mental health) | 34.4 | 26.7 | +7.7 [+4.1, +11.7] | 40 / 18 | – (near chance) |
| sarvam-1 | 2.53B | D→M (Vashantor, then mental health on Standard) | 99.5 | 87.1 | +12.4 [+8.9, +16.1] | 99 / 75 | 0.81 |
| sarvam-1 | 2.53B | control→M (Vashantor Standard→Standard copy, then mental health) | 98.0 | 77.6 | +20.4 [+16.0, +24.9] | 97 / 61 | 0.69 |
| sarvam-1 | 2.53B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 78.7 | +19.3 [+15.1, +23.8] | 96 / 61 | 0.70 |
| sarvam-1 | 2.53B | D translates → M answers | 98.0 | 90.0 | +8.0 [+4.7, +11.6] | 96 / 90 | 0.88 |
| gemma-2-2b-it | 2.61B | zero-shot | 38.5 | 36.7 | +1.7 [-1.2, +4.7] | 73 / 69 | – (near chance) |
| gemma-2-2b-it | 2.61B | M (mental health, Standard) | 97.0 | 90.1 | +6.9 [+4.1, +10.0] | 97 / 89 | 0.89 |
| gemma-2-2b-it | 2.61B | M-dia (mental health, dialect text) | 95.5 | 95.5 | -0.0 [-2.5, +2.3] | 93 / 93 | 1.00 |
| gemma-2-2b-it | 2.61B | M-both (mental health, Standard + dialect) | 98.5 | 96.3 | +2.2 [+0.1, +4.4] | 96 / 93 | 0.97 |
| gemma-2-2b-it | 2.61B | D (Vashantor only, no mental health) | 21.5 | 21.2 | +0.3 [-0.7, +1.5] | 96 / 98 | – (near chance) |
| gemma-2-2b-it | 2.61B | D→M (Vashantor, then mental health on Standard) | 97.5 | 94.8 | +2.7 [+0.1, +5.6] | 94 / 90 | 0.96 |
| gemma-2-2b-it | 2.61B | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 90.8 | +6.2 [+3.2, +9.5] | 93 / 85 | 0.90 |
| gemma-2-2b-it | 2.61B | M re-run, raw dialect (pair for D translates → M) | 97.0 | 90.1 | +6.9 [+4.1, +10.0] | 97 / 89 | 0.89 |
| gemma-2-2b-it | 2.61B | D translates → M answers | 97.0 | 92.8 | +4.2 [+2.0, +6.7] | 97 / 96 | 0.93 |
| Qwen2.5-3B-Instruct | 3.09B | zero-shot | 62.6 | 52.5 | +10.1 [+4.6, +16.1] | 69 / 37 | 0.66 |
| Qwen2.5-3B-Instruct | 3.09B | M (mental health, Standard) | 95.5 | 81.5 | +14.0 [+10.7, +18.1] | 93 / 66 | 0.77 |
| Qwen2.5-3B-Instruct | 3.09B | M-dia (mental health, dialect text) | 97.0 | 94.4 | +2.7 [+1.0, +4.4] | 97 / 95 | 0.96 |
| Qwen2.5-3B-Instruct | 3.09B | M-both (mental health, Standard + dialect) | 98.5 | 95.5 | +3.0 [+1.8, +4.5] | 97 / 94 | 0.95 |
| Qwen2.5-3B-Instruct | 3.09B | D (Vashantor only, no mental health) | 69.2 | 65.6 | +3.6 [-0.3, +7.8] | 54 / 45 | 0.90 |
| Qwen2.5-3B-Instruct | 3.09B | D→M (Vashantor, then mental health on Standard) | 95.1 | 91.5 | +3.6 [+0.8, +6.3] | 94 / 85 | 0.94 |
| Qwen2.5-3B-Instruct | 3.09B | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 85.7 | +10.8 [+7.8, +14.0] | 93 / 75 | 0.83 |
| Qwen2.5-3B-Instruct | 3.09B | M re-run, raw dialect (pair for D translates → M) | 94.5 | 83.5 | +11.0 [+7.8, +14.7] | 91 / 68 | 0.82 |
| Qwen2.5-3B-Instruct | 3.09B | D translates → M answers | 94.5 | 86.3 | +8.2 [+4.2, +12.1] | 91 / 79 | 0.87 |
| Llama-3.2-3B-Instruct | 3.21B | zero-shot | 41.1 | 34.2 | +6.9 [+3.1, +10.5] | 55 / 49 | – (near chance) |
| Llama-3.2-3B-Instruct | 3.21B | M (mental health, Standard) | 96.0 | 88.1 | +8.0 [+5.0, +10.7] | 91 / 90 | 0.87 |
| Llama-3.2-3B-Instruct | 3.21B | M-dia (mental health, dialect text) | 96.5 | 95.8 | +0.7 [-2.0, +3.2] | 93 / 96 | 0.99 |
| Llama-3.2-3B-Instruct | 3.21B | M-both (mental health, Standard + dialect) | 97.0 | 96.6 | +0.4 [-2.4, +2.7] | 96 / 97 | 0.99 |
| Llama-3.2-3B-Instruct | 3.21B | D (Vashantor only, no mental health) | 38.5 | 37.7 | +0.8 [-1.0, +2.5] | 49 / 48 | – (near chance) |
| Llama-3.2-3B-Instruct | 3.21B | D→M (Vashantor, then mental health on Standard) | 96.5 | 96.1 | +0.4 [-2.0, +2.5] | 94 / 97 | 0.99 |
| Llama-3.2-3B-Instruct | 3.21B | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 89.6 | +5.9 [+3.0, +8.9] | 91 / 95 | 0.91 |
| Llama-3.2-3B-Instruct | 3.21B | M re-run, raw dialect (pair for D translates → M) | 95.5 | 87.5 | +8.0 [+4.5, +11.0] | 93 / 93 | 0.87 |
| Llama-3.2-3B-Instruct | 3.21B | D translates → M answers | 95.5 | 89.5 | +6.0 [+2.5, +9.6] | 93 / 94 | 0.90 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | zero-shot | 24.7 | 20.3 | +4.4 [+0.5, +8.3] | 99 / 98 | – (near chance) |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M (mental health, Standard) | 96.0 | 87.3 | +8.7 [+5.8, +11.7] | 96 / 90 | 0.86 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M-dia (mental health, dialect text) | 90.6 | 91.8 | -1.2 [-5.1, +2.7] | 85 / 93 | 1.02 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M-both (mental health, Standard + dialect) | 96.0 | 94.2 | +1.8 [-0.9, +4.7] | 93 / 92 | 0.97 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | D (Vashantor only, no mental health) | 16.5 | 16.6 | -0.1 [-0.5, +0.0] | 0 / 0 | – (near chance) |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | D→M (Vashantor, then mental health on Standard) | 94.0 | 90.6 | +3.5 [-0.0, +6.9] | 93 / 87 | 0.94 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | control→M (Vashantor Standard→Standard copy, then mental health) | 99.0 | 82.5 | +16.6 [+12.4, +20.6] | 99 / 98 | 0.75 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | M re-run, raw dialect (pair for D translates → M) | 95.5 | 87.3 | +8.2 [+5.1, +11.7] | 93 / 91 | 0.87 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | D translates → M answers | 95.5 | 87.2 | +8.3 [+4.4, +12.4] | 93 / 97 | 0.87 |

## Risk-tier macro-F1 per variety

| model | system | Standard | Chittagonian | Noakhailla | Sylheti | Barishali | Mymensinghia |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | zero-shot | 29.6 | 25.9 | 23.1 | 27.4 | 27.5 | 28.5 |
| Qwen3-0.6B | M (mental health, Standard) | 93.1 | 79.5 | 81.0 | 83.1 | 80.9 | 85.5 |
| Qwen3-0.6B | M-dia (mental health, dialect text) | 83.1 | 82.0 | 82.1 | 84.6 | 83.7 | 86.6 |
| Qwen3-0.6B | M-both (mental health, Standard + dialect) | 86.1 | 86.6 | 85.7 | 89.0 | 88.1 | 85.7 |
| Qwen3-0.6B | D (Vashantor only, no mental health) | 25.3 | 26.2 | 25.1 | 25.7 | 21.3 | 27.4 |
| Qwen3-0.6B | D→M (Vashantor, then mental health on Standard) | 88.0 | 80.2 | 83.2 | 84.1 | 79.7 | 83.6 |
| Qwen3-0.6B | control→M (Vashantor Standard→Standard copy, then mental health) | 90.2 | 72.2 | 76.1 | 78.8 | 77.2 | 82.2 |
| Qwen3-0.6B | M re-run, raw dialect (pair for D translates → M) | 92.1 | 80.0 | 81.5 | 81.7 | 82.0 | 87.1 |
| Qwen3-0.6B | D translates → M answers | 92.1 | 84.5 | 83.4 | 88.5 | 82.3 | 87.0 |
| Qwen3.5-0.8B | zero-shot | 18.7 | 16.7 | 16.7 | 17.7 | 17.7 | 17.7 |
| Qwen3.5-0.8B | M (mental health, Standard) | 98.0 | 86.6 | 90.5 | 93.1 | 88.0 | 94.5 |
| Qwen3.5-0.8B | M-dia (mental health, dialect text) | 97.0 | 92.0 | 94.5 | 96.0 | 93.0 | 93.6 |
| Qwen3.5-0.8B | M-both (mental health, Standard + dialect) | 98.5 | 93.1 | 96.0 | 97.0 | 97.0 | 96.5 |
| Qwen3.5-0.8B | D (Vashantor only, no mental health) | 43.2 | 40.9 | 39.8 | 39.8 | 38.0 | 42.9 |
| Qwen3.5-0.8B | D→M (Vashantor, then mental health on Standard) | 97.0 | 89.6 | 96.0 | 95.5 | 93.5 | 96.0 |
| Qwen3.5-0.8B | control→M (Vashantor Standard→Standard copy, then mental health) | 94.1 | 60.0 | 67.1 | 75.3 | 66.8 | 77.5 |
| Qwen3.5-0.8B | M re-run, raw dialect (pair for D translates → M) | 98.0 | 89.6 | 89.0 | 94.0 | 92.5 | 95.0 |
| Qwen3.5-0.8B | D translates → M answers | 98.0 | 91.1 | 95.0 | 96.5 | 94.0 | 96.5 |
| gemma-3-1b-it | zero-shot | 23.2 | 19.0 | 21.7 | 21.7 | 21.8 | 23.0 |
| gemma-3-1b-it | M (mental health, Standard) | 94.0 | 69.3 | 80.5 | 80.2 | 83.6 | 85.1 |
| gemma-3-1b-it | M-dia (mental health, dialect text) | 92.0 | 88.0 | 91.5 | 92.0 | 91.5 | 92.6 |
| gemma-3-1b-it | M-both (mental health, Standard + dialect) | 96.0 | 88.5 | 92.5 | 91.0 | 95.0 | 93.0 |
| gemma-3-1b-it | D (Vashantor only, no mental health) | 18.7 | 16.7 | 17.7 | 18.7 | 18.7 | 17.7 |
| gemma-3-1b-it | D→M (Vashantor, then mental health on Standard) | 97.0 | 87.1 | 90.1 | 91.1 | 90.0 | 93.5 |
| gemma-3-1b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 60.5 | 73.7 | 73.1 | 71.7 | 82.7 |
| gemma-3-1b-it | M re-run, raw dialect (pair for D translates → M) | 94.0 | 69.3 | 80.5 | 80.2 | 83.6 | 85.1 |
| gemma-3-1b-it | D translates → M answers | 94.0 | 82.3 | 81.1 | 83.5 | 87.0 | 88.0 |
| TigerLLM-1B-it | zero-shot | 30.4 | 16.7 | 21.6 | 18.3 | 22.5 | 24.8 |
| TigerLLM-1B-it | M (mental health, Standard) | 98.0 | 77.7 | 87.5 | 89.5 | 88.1 | 90.1 |
| TigerLLM-1B-it | M-dia (mental health, dialect text) | 94.5 | 90.6 | 93.6 | 95.5 | 95.5 | 96.0 |
| TigerLLM-1B-it | M-both (mental health, Standard + dialect) | 97.5 | 89.6 | 95.0 | 94.0 | 95.0 | 97.5 |
| TigerLLM-1B-it | D (Vashantor only, no mental health) | 44.0 | 42.2 | 37.6 | 41.9 | 41.9 | 44.0 |
| TigerLLM-1B-it | D→M (Vashantor, then mental health on Standard) | 96.5 | 89.1 | 91.0 | 92.5 | 91.5 | 97.0 |
| TigerLLM-1B-it | control→M (Vashantor Standard→Standard copy, then mental health) | 96.0 | 74.7 | 81.2 | 83.7 | 82.7 | 87.6 |
| TigerLLM-1B-it | M re-run, raw dialect (pair for D translates → M) | 98.0 | 77.7 | 87.5 | 89.5 | 88.1 | 90.1 |
| TigerLLM-1B-it | D translates → M answers | 98.0 | 78.9 | 87.1 | 85.6 | 91.5 | 92.0 |
| BanglaLLama-3.2-1b-instruct-merged | zero-shot | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| BanglaLLama-3.2-1b-instruct-merged | M (mental health, Standard) | 96.5 | 87.6 | 89.1 | 93.0 | 87.7 | 93.0 |
| BanglaLLama-3.2-1b-instruct-merged | M-dia (mental health, dialect text) | 96.0 | 91.6 | 94.5 | 95.0 | 92.6 | 93.6 |
| BanglaLLama-3.2-1b-instruct-merged | M-both (mental health, Standard + dialect) | 97.5 | 91.5 | 94.0 | 96.0 | 95.5 | 94.5 |
| BanglaLLama-3.2-1b-instruct-merged | D (Vashantor only, no mental health) | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| BanglaLLama-3.2-1b-instruct-merged | D→M (Vashantor, then mental health on Standard) | 97.5 | 93.5 | 93.5 | 92.6 | 91.1 | 94.0 |
| BanglaLLama-3.2-1b-instruct-merged | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 90.6 | 91.1 | 91.1 | 89.1 | 91.6 |
| BanglaLLama-3.2-1b-instruct-merged | M re-run, raw dialect (pair for D translates → M) | 96.5 | 89.1 | 90.6 | 93.0 | 88.1 | 93.0 |
| BanglaLLama-3.2-1b-instruct-merged | D translates → M answers | 96.5 | 85.5 | 88.6 | 90.6 | 90.6 | 93.1 |
| Llama-3.2-1B-Instruct | zero-shot | 32.6 | 26.8 | 28.5 | 30.9 | 31.4 | 28.3 |
| Llama-3.2-1B-Instruct | M (mental health, Standard) | 96.5 | 83.4 | 87.3 | 88.7 | 80.4 | 89.2 |
| Llama-3.2-1B-Instruct | M-dia (mental health, dialect text) | 95.5 | 94.1 | 95.1 | 94.6 | 91.6 | 94.1 |
| Llama-3.2-1B-Instruct | M-both (mental health, Standard + dialect) | 97.5 | 95.0 | 94.5 | 95.0 | 93.6 | 93.6 |
| Llama-3.2-1B-Instruct | D (Vashantor only, no mental health) | 21.6 | 16.7 | 16.8 | 16.7 | 17.8 | 16.9 |
| Llama-3.2-1B-Instruct | D→M (Vashantor, then mental health on Standard) | 96.5 | 86.8 | 91.0 | 91.1 | 91.6 | 92.1 |
| Llama-3.2-1B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 77.9 | 85.1 | 87.7 | 82.8 | 87.2 |
| Llama-3.2-1B-Instruct | M re-run, raw dialect (pair for D translates → M) | 96.5 | 82.2 | 85.9 | 91.1 | 82.7 | 89.1 |
| Llama-3.2-1B-Instruct | D translates → M answers | 96.5 | 80.5 | 84.6 | 86.6 | 85.5 | 87.2 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | zero-shot | 16.7 | 16.7 | 16.5 | 16.5 | 16.5 | 16.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M (mental health, Standard) | 89.6 | 59.9 | 72.1 | 67.5 | 67.7 | 78.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 61.1 | 66.5 | 77.2 | 75.8 | 77.1 | 77.4 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 83.3 | 83.0 | 86.1 | 84.0 | 87.4 | 86.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 14.2 | 18.0 | 23.1 | 20.2 | 13.0 | 16.1 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D→M (Vashantor, then mental health on Standard) | 93.1 | 60.7 | 72.3 | 71.4 | 70.3 | 79.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 76.6 | 26.0 | 39.6 | 35.3 | 31.8 | 43.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 89.6 | 59.9 | 72.1 | 67.5 | 67.7 | 78.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D translates → M answers | 89.6 | 79.6 | 84.6 | 84.1 | 84.6 | 87.6 |
| Qwen3-1.7B | zero-shot | 40.4 | 37.4 | 40.1 | 39.0 | 38.0 | 40.9 |
| Qwen3-1.7B | M (mental health, Standard) | 93.0 | 85.6 | 87.5 | 85.9 | 87.1 | 90.0 |
| Qwen3-1.7B | M-dia (mental health, dialect text) | 92.0 | 88.6 | 88.1 | 90.5 | 91.6 | 92.1 |
| Qwen3-1.7B | M-both (mental health, Standard + dialect) | 93.0 | 90.6 | 93.5 | 92.5 | 93.5 | 92.6 |
| Qwen3-1.7B | D (Vashantor only, no mental health) | 21.4 | 17.7 | 20.3 | 20.1 | 19.0 | 22.1 |
| Qwen3-1.7B | D→M (Vashantor, then mental health on Standard) | 93.0 | 85.2 | 85.6 | 86.8 | 86.0 | 87.1 |
| Qwen3-1.7B | control→M (Vashantor Standard→Standard copy, then mental health) | 93.0 | 82.6 | 85.0 | 85.8 | 87.5 | 88.6 |
| Qwen3-1.7B | M re-run, raw dialect (pair for D translates → M) | 94.0 | 86.2 | 87.1 | 84.3 | 86.1 | 88.5 |
| Qwen3-1.7B | D translates → M answers | 94.0 | 86.1 | 88.1 | 84.5 | 87.6 | 85.5 |
| Qwen3.5-2B | zero-shot | 47.1 | 22.1 | 34.3 | 38.4 | 35.7 | 41.8 |
| Qwen3.5-2B | M (mental health, Standard) | 99.0 | 83.6 | 90.0 | 92.0 | 89.6 | 93.0 |
| Qwen3.5-2B | M-dia (mental health, dialect text) | 97.0 | 92.0 | 98.0 | 98.0 | 97.0 | 98.5 |
| Qwen3.5-2B | M-both (mental health, Standard + dialect) | 98.5 | 95.5 | 97.0 | 98.5 | 96.5 | 98.5 |
| Qwen3.5-2B | D (Vashantor only, no mental health) | 58.0 | 46.2 | 52.1 | 57.2 | 51.0 | 61.2 |
| Qwen3.5-2B | D→M (Vashantor, then mental health on Standard) | 96.5 | 89.2 | 94.1 | 96.0 | 98.0 | 97.5 |
| Qwen3.5-2B | control→M (Vashantor Standard→Standard copy, then mental health) | 98.5 | 83.2 | 92.1 | 93.0 | 92.6 | 94.1 |
| Qwen3.5-2B | M re-run, raw dialect (pair for D translates → M) | 97.5 | 84.1 | 90.6 | 91.5 | 91.1 | 92.5 |
| Qwen3.5-2B | D translates → M answers | 97.5 | 89.0 | 91.5 | 91.0 | 96.0 | 94.0 |
| sarvam-1 | zero-shot | 45.9 | 23.9 | 23.9 | 24.6 | 29.9 | 33.0 |
| sarvam-1 | M (mental health, Standard) | 98.0 | 73.2 | 77.0 | 76.0 | 79.1 | 85.8 |
| sarvam-1 | M-dia (mental health, dialect text) | 82.5 | 89.6 | 93.5 | 95.0 | 93.5 | 96.5 |
| sarvam-1 | M-both (mental health, Standard + dialect) | 98.0 | 92.6 | 95.0 | 97.0 | 96.0 | 97.0 |
| sarvam-1 | D (Vashantor only, no mental health) | 34.4 | 27.2 | 29.2 | 26.3 | 27.2 | 23.9 |
| sarvam-1 | D→M (Vashantor, then mental health on Standard) | 99.5 | 83.8 | 85.2 | 89.7 | 87.7 | 88.8 |
| sarvam-1 | control→M (Vashantor Standard→Standard copy, then mental health) | 98.0 | 71.1 | 77.5 | 76.3 | 79.5 | 83.9 |
| sarvam-1 | M re-run, raw dialect (pair for D translates → M) | 98.0 | 73.3 | 77.6 | 77.7 | 78.6 | 86.3 |
| sarvam-1 | D translates → M answers | 98.0 | 86.8 | 91.2 | 90.7 | 89.7 | 91.7 |
| gemma-2-2b-it | zero-shot | 38.5 | 38.3 | 34.5 | 36.0 | 36.7 | 38.1 |
| gemma-2-2b-it | M (mental health, Standard) | 97.0 | 88.1 | 90.0 | 90.6 | 89.1 | 92.6 |
| gemma-2-2b-it | M-dia (mental health, dialect text) | 95.5 | 92.5 | 95.5 | 98.0 | 95.5 | 96.0 |
| gemma-2-2b-it | M-both (mental health, Standard + dialect) | 98.5 | 93.6 | 98.0 | 96.5 | 96.5 | 97.0 |
| gemma-2-2b-it | D (Vashantor only, no mental health) | 21.5 | 20.0 | 21.3 | 21.4 | 20.4 | 22.9 |
| gemma-2-2b-it | D→M (Vashantor, then mental health on Standard) | 97.5 | 94.5 | 96.0 | 94.5 | 93.6 | 95.5 |
| gemma-2-2b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 97.0 | 88.5 | 91.0 | 91.6 | 91.1 | 92.0 |
| gemma-2-2b-it | M re-run, raw dialect (pair for D translates → M) | 97.0 | 88.1 | 90.0 | 90.6 | 89.1 | 92.6 |
| gemma-2-2b-it | D translates → M answers | 97.0 | 92.5 | 93.0 | 91.6 | 93.0 | 94.0 |
| Qwen2.5-3B-Instruct | zero-shot | 62.6 | 49.9 | 44.4 | 56.4 | 50.3 | 61.6 |
| Qwen2.5-3B-Instruct | M (mental health, Standard) | 95.5 | 72.6 | 79.2 | 82.3 | 84.2 | 89.2 |
| Qwen2.5-3B-Instruct | M-dia (mental health, dialect text) | 97.0 | 92.6 | 94.5 | 95.0 | 94.1 | 95.5 |
| Qwen2.5-3B-Instruct | M-both (mental health, Standard + dialect) | 98.5 | 93.6 | 96.0 | 96.0 | 94.6 | 97.5 |
| Qwen2.5-3B-Instruct | D (Vashantor only, no mental health) | 69.2 | 65.9 | 60.0 | 65.0 | 67.2 | 69.9 |
| Qwen2.5-3B-Instruct | D→M (Vashantor, then mental health on Standard) | 95.1 | 88.2 | 91.6 | 92.6 | 92.1 | 93.1 |
| Qwen2.5-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 96.5 | 78.9 | 86.5 | 85.7 | 85.7 | 91.7 |
| Qwen2.5-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 94.5 | 75.5 | 82.1 | 84.2 | 85.1 | 90.6 |
| Qwen2.5-3B-Instruct | D translates → M answers | 94.5 | 84.9 | 86.3 | 86.2 | 86.8 | 87.6 |
| Llama-3.2-3B-Instruct | zero-shot | 41.1 | 30.6 | 31.4 | 34.1 | 36.5 | 38.4 |
| Llama-3.2-3B-Instruct | M (mental health, Standard) | 96.0 | 81.5 | 86.2 | 90.6 | 87.6 | 94.5 |
| Llama-3.2-3B-Instruct | M-dia (mental health, dialect text) | 96.5 | 92.5 | 97.0 | 97.5 | 96.0 | 96.0 |
| Llama-3.2-3B-Instruct | M-both (mental health, Standard + dialect) | 97.0 | 96.0 | 96.5 | 96.5 | 96.0 | 98.0 |
| Llama-3.2-3B-Instruct | D (Vashantor only, no mental health) | 38.5 | 35.8 | 34.4 | 40.0 | 39.4 | 39.0 |
| Llama-3.2-3B-Instruct | D→M (Vashantor, then mental health on Standard) | 96.5 | 92.0 | 96.5 | 98.0 | 97.0 | 97.0 |
| Llama-3.2-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 95.5 | 81.9 | 88.0 | 95.0 | 89.6 | 93.5 |
| Llama-3.2-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 95.5 | 79.9 | 87.1 | 89.6 | 87.0 | 94.1 |
| Llama-3.2-3B-Instruct | D translates → M answers | 95.5 | 88.6 | 89.5 | 90.1 | 88.1 | 91.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | zero-shot | 24.7 | 19.3 | 21.5 | 20.7 | 19.3 | 20.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M (mental health, Standard) | 96.0 | 77.9 | 85.6 | 89.5 | 91.4 | 92.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 90.6 | 87.1 | 91.1 | 95.0 | 90.6 | 95.0 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 96.0 | 89.0 | 94.5 | 94.0 | 96.0 | 97.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 16.5 | 16.7 | 16.5 | 16.7 | 16.7 | 16.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D→M (Vashantor, then mental health on Standard) | 94.0 | 79.7 | 91.6 | 93.0 | 94.5 | 94.0 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 99.0 | 72.1 | 84.1 | 82.9 | 83.7 | 89.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 95.5 | 78.3 | 86.1 | 88.5 | 90.9 | 92.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D translates → M answers | 95.5 | 82.5 | 90.1 | 87.7 | 88.3 | 87.3 |

## Condition and referral (macro-F1, Standard / dialect mean)

| model | system | condition | referral |
|---|---|---|---|
| Qwen3-0.6B | zero-shot | 14.3 / 15.1 | 8.8 / 10.2 |
| Qwen3-0.6B | M (mental health, Standard) | 49.6 / 45.8 | 75.1 / 56.5 |
| Qwen3-0.6B | M-dia (mental health, dialect text) | 42.7 / 43.1 | 59.3 / 57.4 |
| Qwen3-0.6B | M-both (mental health, Standard + dialect) | 45.0 / 46.6 | 58.9 / 59.8 |
| Qwen3-0.6B | D (Vashantor only, no mental health) | 8.0 / 8.0 | 9.3 / 8.7 |
| Qwen3-0.6B | D→M (Vashantor, then mental health on Standard) | 60.4 / 53.5 | 65.9 / 62.2 |
| Qwen3-0.6B | control→M (Vashantor Standard→Standard copy, then mental health) | 52.4 / 41.7 | 62.8 / 52.4 |
| Qwen3-0.6B | M re-run, raw dialect (pair for D translates → M) | 51.6 / 44.6 | 74.4 / 57.4 |
| Qwen3-0.6B | D translates → M answers | 51.6 / 49.2 | 74.4 / 68.2 |
| Qwen3.5-0.8B | zero-shot | 20.8 / 18.4 | 13.2 / 14.3 |
| Qwen3.5-0.8B | M (mental health, Standard) | 69.8 / 54.9 | 86.9 / 70.9 |
| Qwen3.5-0.8B | M-dia (mental health, dialect text) | 67.3 / 62.5 | 80.4 / 75.2 |
| Qwen3.5-0.8B | M-both (mental health, Standard + dialect) | 71.2 / 66.0 | 84.0 / 82.4 |
| Qwen3.5-0.8B | D (Vashantor only, no mental health) | 18.1 / 16.0 | 14.7 / 13.8 |
| Qwen3.5-0.8B | D→M (Vashantor, then mental health on Standard) | 72.7 / 64.6 | 81.3 / 77.4 |
| Qwen3.5-0.8B | control→M (Vashantor Standard→Standard copy, then mental health) | 48.5 / 42.5 | 61.2 / 48.4 |
| Qwen3.5-0.8B | M re-run, raw dialect (pair for D translates → M) | 72.5 / 59.4 | 88.7 / 74.0 |
| Qwen3.5-0.8B | D translates → M answers | 72.5 / 61.0 | 88.7 / 82.5 |
| gemma-3-1b-it | zero-shot | 51.6 / 43.7 | 31.7 / 21.9 |
| gemma-3-1b-it | M (mental health, Standard) | 72.9 / 59.9 | 77.9 / 62.1 |
| gemma-3-1b-it | M-dia (mental health, dialect text) | 67.0 / 64.4 | 61.5 / 64.9 |
| gemma-3-1b-it | M-both (mental health, Standard + dialect) | 71.5 / 65.3 | 70.3 / 66.7 |
| gemma-3-1b-it | D (Vashantor only, no mental health) | 9.8 / 9.5 | 13.2 / 13.4 |
| gemma-3-1b-it | D→M (Vashantor, then mental health on Standard) | 76.4 / 68.0 | 85.1 / 73.5 |
| gemma-3-1b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 69.7 / 55.4 | 73.3 / 53.6 |
| gemma-3-1b-it | M re-run, raw dialect (pair for D translates → M) | 72.9 / 59.9 | 77.9 / 62.1 |
| gemma-3-1b-it | D translates → M answers | 72.9 / 59.5 | 77.9 / 64.6 |
| TigerLLM-1B-it | zero-shot | 20.6 / 17.6 | 14.1 / 11.9 |
| TigerLLM-1B-it | M (mental health, Standard) | 78.7 / 65.8 | 75.3 / 60.5 |
| TigerLLM-1B-it | M-dia (mental health, dialect text) | 73.8 / 69.0 | 59.6 / 66.1 |
| TigerLLM-1B-it | M-both (mental health, Standard + dialect) | 76.7 / 67.9 | 66.2 / 66.8 |
| TigerLLM-1B-it | D (Vashantor only, no mental health) | 22.1 / 20.2 | 6.3 / 7.2 |
| TigerLLM-1B-it | D→M (Vashantor, then mental health on Standard) | 80.2 / 68.8 | 80.2 / 72.7 |
| TigerLLM-1B-it | control→M (Vashantor Standard→Standard copy, then mental health) | 73.1 / 63.4 | 74.8 / 63.9 |
| TigerLLM-1B-it | M re-run, raw dialect (pair for D translates → M) | 78.7 / 65.8 | 75.3 / 60.5 |
| TigerLLM-1B-it | D translates → M answers | 78.7 / 66.2 | 75.3 / 61.2 |
| BanglaLLama-3.2-1b-instruct-merged | zero-shot | 8.0 / 8.0 | 7.8 / 8.5 |
| BanglaLLama-3.2-1b-instruct-merged | M (mental health, Standard) | 66.0 / 57.6 | 77.6 / 64.1 |
| BanglaLLama-3.2-1b-instruct-merged | M-dia (mental health, dialect text) | 55.4 / 50.4 | 68.2 / 67.1 |
| BanglaLLama-3.2-1b-instruct-merged | M-both (mental health, Standard + dialect) | 67.3 / 61.7 | 67.0 / 65.1 |
| BanglaLLama-3.2-1b-instruct-merged | D (Vashantor only, no mental health) | 8.0 / 8.0 | 5.6 / 5.6 |
| BanglaLLama-3.2-1b-instruct-merged | D→M (Vashantor, then mental health on Standard) | 68.5 / 59.3 | 70.5 / 69.4 |
| BanglaLLama-3.2-1b-instruct-merged | control→M (Vashantor Standard→Standard copy, then mental health) | 61.1 / 50.0 | 73.2 / 66.8 |
| BanglaLLama-3.2-1b-instruct-merged | M re-run, raw dialect (pair for D translates → M) | 66.3 / 58.4 | 76.4 / 66.2 |
| BanglaLLama-3.2-1b-instruct-merged | D translates → M answers | 66.3 / 57.3 | 76.4 / 69.5 |
| Llama-3.2-1B-Instruct | zero-shot | 8.0 / 8.0 | 10.8 / 13.5 |
| Llama-3.2-1B-Instruct | M (mental health, Standard) | 62.3 / 54.4 | 70.9 / 59.1 |
| Llama-3.2-1B-Instruct | M-dia (mental health, dialect text) | 56.6 / 52.7 | 65.5 / 62.3 |
| Llama-3.2-1B-Instruct | M-both (mental health, Standard + dialect) | 63.6 / 55.6 | 67.2 / 63.7 |
| Llama-3.2-1B-Instruct | D (Vashantor only, no mental health) | 8.0 / 8.0 | 10.0 / 10.0 |
| Llama-3.2-1B-Instruct | D→M (Vashantor, then mental health on Standard) | 59.4 / 59.1 | 76.0 / 63.6 |
| Llama-3.2-1B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 54.7 / 47.2 | 71.1 / 56.1 |
| Llama-3.2-1B-Instruct | M re-run, raw dialect (pair for D translates → M) | 62.2 / 53.1 | 73.4 / 59.7 |
| Llama-3.2-1B-Instruct | D translates → M answers | 62.2 / 55.3 | 73.4 / 57.1 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | zero-shot | 13.2 / 9.2 | 5.8 / 6.0 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M (mental health, Standard) | 64.0 / 55.5 | 68.3 / 49.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 34.9 / 38.4 | 39.9 / 48.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 54.5 / 55.0 | 52.9 / 53.1 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 17.1 / 15.9 | 6.8 / 11.6 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D→M (Vashantor, then mental health on Standard) | 62.3 / 59.6 | 76.4 / 54.4 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 30.1 / 24.1 | 44.2 / 21.1 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 64.0 / 55.5 | 68.3 / 49.5 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | D translates → M answers | 64.0 / 54.2 | 68.3 / 57.7 |
| Qwen3-1.7B | zero-shot | 28.5 / 23.3 | 20.7 / 22.0 |
| Qwen3-1.7B | M (mental health, Standard) | 68.3 / 64.3 | 65.9 / 56.1 |
| Qwen3-1.7B | M-dia (mental health, dialect text) | 71.1 / 65.9 | 67.0 / 63.9 |
| Qwen3-1.7B | M-both (mental health, Standard + dialect) | 73.9 / 71.5 | 63.9 / 63.6 |
| Qwen3-1.7B | D (Vashantor only, no mental health) | 16.8 / 17.4 | 11.8 / 10.8 |
| Qwen3-1.7B | D→M (Vashantor, then mental health on Standard) | 71.3 / 67.0 | 65.7 / 58.5 |
| Qwen3-1.7B | control→M (Vashantor Standard→Standard copy, then mental health) | 72.0 / 64.5 | 73.2 / 57.4 |
| Qwen3-1.7B | M re-run, raw dialect (pair for D translates → M) | 70.7 / 63.9 | 64.8 / 55.3 |
| Qwen3-1.7B | D translates → M answers | 70.7 / 66.1 | 64.8 / 63.2 |
| Qwen3.5-2B | zero-shot | 26.8 / 24.5 | 28.2 / 22.7 |
| Qwen3.5-2B | M (mental health, Standard) | 74.9 / 66.4 | 85.8 / 72.9 |
| Qwen3.5-2B | M-dia (mental health, dialect text) | 78.4 / 72.0 | 72.6 / 72.7 |
| Qwen3.5-2B | M-both (mental health, Standard + dialect) | 75.9 / 73.7 | 84.3 / 83.1 |
| Qwen3.5-2B | D (Vashantor only, no mental health) | 35.5 / 33.3 | 23.1 / 22.7 |
| Qwen3.5-2B | D→M (Vashantor, then mental health on Standard) | 72.6 / 66.9 | 82.8 / 78.1 |
| Qwen3.5-2B | control→M (Vashantor Standard→Standard copy, then mental health) | 77.6 / 65.4 | 86.3 / 74.9 |
| Qwen3.5-2B | M re-run, raw dialect (pair for D translates → M) | 78.4 / 70.6 | 88.0 / 74.8 |
| Qwen3.5-2B | D translates → M answers | 78.4 / 69.6 | 88.0 / 81.5 |
| sarvam-1 | zero-shot | 21.5 / 17.1 | 14.2 / 13.5 |
| sarvam-1 | M (mental health, Standard) | 79.8 / 61.8 | 89.3 / 66.8 |
| sarvam-1 | M-dia (mental health, dialect text) | 74.2 / 66.8 | 78.4 / 81.4 |
| sarvam-1 | M-both (mental health, Standard + dialect) | 73.6 / 66.5 | 85.1 / 80.2 |
| sarvam-1 | D (Vashantor only, no mental health) | 21.0 / 16.8 | 13.9 / 13.7 |
| sarvam-1 | D→M (Vashantor, then mental health on Standard) | 72.9 / 66.7 | 78.4 / 68.6 |
| sarvam-1 | control→M (Vashantor Standard→Standard copy, then mental health) | 78.6 / 59.5 | 87.1 / 64.2 |
| sarvam-1 | M re-run, raw dialect (pair for D translates → M) | 79.3 / 61.8 | 89.3 / 67.5 |
| sarvam-1 | D translates → M answers | 79.3 / 64.3 | 89.3 / 77.2 |
| gemma-2-2b-it | zero-shot | 30.2 / 21.5 | 37.7 / 32.8 |
| gemma-2-2b-it | M (mental health, Standard) | 79.2 / 69.3 | 90.5 / 72.6 |
| gemma-2-2b-it | M-dia (mental health, dialect text) | 81.4 / 75.7 | 67.6 / 71.8 |
| gemma-2-2b-it | M-both (mental health, Standard + dialect) | 80.8 / 76.6 | 82.3 / 81.3 |
| gemma-2-2b-it | D (Vashantor only, no mental health) | 16.0 / 14.6 | 25.2 / 23.9 |
| gemma-2-2b-it | D→M (Vashantor, then mental health on Standard) | 78.0 / 70.4 | 81.6 / 75.6 |
| gemma-2-2b-it | control→M (Vashantor Standard→Standard copy, then mental health) | 75.9 / 69.3 | 79.3 / 69.4 |
| gemma-2-2b-it | M re-run, raw dialect (pair for D translates → M) | 79.2 / 69.3 | 90.5 / 72.6 |
| gemma-2-2b-it | D translates → M answers | 79.2 / 73.8 | 90.5 / 79.5 |
| Qwen2.5-3B-Instruct | zero-shot | 32.6 / 29.4 | 21.8 / 20.3 |
| Qwen2.5-3B-Instruct | M (mental health, Standard) | 76.4 / 64.7 | 81.7 / 61.6 |
| Qwen2.5-3B-Instruct | M-dia (mental health, dialect text) | 74.5 / 70.4 | 68.9 / 65.0 |
| Qwen2.5-3B-Instruct | M-both (mental health, Standard + dialect) | 70.9 / 71.5 | 70.3 / 68.1 |
| Qwen2.5-3B-Instruct | D (Vashantor only, no mental health) | 35.3 / 28.0 | 37.9 / 39.1 |
| Qwen2.5-3B-Instruct | D→M (Vashantor, then mental health on Standard) | 78.8 / 69.3 | 65.9 / 61.0 |
| Qwen2.5-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 72.5 / 64.9 | 64.1 / 58.2 |
| Qwen2.5-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 76.5 / 64.3 | 80.7 / 62.7 |
| Qwen2.5-3B-Instruct | D translates → M answers | 76.5 / 63.2 | 80.7 / 61.3 |
| Llama-3.2-3B-Instruct | zero-shot | 40.5 / 30.6 | 10.3 / 11.5 |
| Llama-3.2-3B-Instruct | M (mental health, Standard) | 73.1 / 68.8 | 83.5 / 73.2 |
| Llama-3.2-3B-Instruct | M-dia (mental health, dialect text) | 77.1 / 74.2 | 76.4 / 73.5 |
| Llama-3.2-3B-Instruct | M-both (mental health, Standard + dialect) | 76.2 / 73.9 | 89.1 / 85.1 |
| Llama-3.2-3B-Instruct | D (Vashantor only, no mental health) | 31.2 / 29.9 | 9.4 / 11.7 |
| Llama-3.2-3B-Instruct | D→M (Vashantor, then mental health on Standard) | 79.9 / 72.0 | 85.3 / 83.0 |
| Llama-3.2-3B-Instruct | control→M (Vashantor Standard→Standard copy, then mental health) | 73.9 / 67.2 | 80.7 / 73.1 |
| Llama-3.2-3B-Instruct | M re-run, raw dialect (pair for D translates → M) | 73.8 / 70.0 | 82.4 / 70.3 |
| Llama-3.2-3B-Instruct | D translates → M answers | 73.8 / 67.0 | 82.4 / 71.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | zero-shot | 8.0 / 8.0 | 5.5 / 5.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M (mental health, Standard) | 66.6 / 53.5 | 81.1 / 67.2 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-dia (mental health, dialect text) | 50.8 / 50.2 | 61.8 / 65.2 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M-both (mental health, Standard + dialect) | 52.5 / 54.2 | 70.0 / 65.3 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D (Vashantor only, no mental health) | 8.0 / 8.0 | 5.8 / 5.8 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D→M (Vashantor, then mental health on Standard) | 67.4 / 63.7 | 80.3 / 74.5 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | control→M (Vashantor Standard→Standard copy, then mental health) | 61.0 / 49.1 | 78.4 / 57.0 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | M re-run, raw dialect (pair for D translates → M) | 66.8 / 53.9 | 78.7 / 67.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | D translates → M answers | 66.8 / 55.6 | 78.7 / 67.3 |

## Across models: what predicts the dialect gap?

| model | params | tokenizer dialect/Std tokens | M-LoRA gap (F1) | high-risk recall drop |
|---|---|---|---|---|
| BanglaLLama-3.2-1b-instruct-merged | 1.24B | 0.981 | +6.4 | +8.1 |
| Llama-3.2-3B-Instruct | 3.21B | 0.981 | +8.0 | +0.6 |
| Llama-3.2-1B-Instruct | 1.24B | 0.981 | +10.7 | +17.0 |
| Qwen3-1.7B | 1.72B | 1.003 | +5.8 | +14.6 |
| Qwen3-0.6B | 0.60B | 1.003 | +11.0 | +24.8 |
| Qwen2.5-3B-Instruct | 3.09B | 1.003 | +14.0 | +26.3 |
| gemma-2-2b-it | 2.61B | 1.075 | +6.9 | +7.8 |
| Qwen3.5-0.8B | 0.75B | 1.137 | +7.5 | +6.9 |
| Qwen3.5-2B | 1.88B | 1.137 | +9.4 | +10.1 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 3.34B | 1.252 | +8.7 | +5.4 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 1.32B | 1.252 | +20.4 | +40.6 |
| TigerLLM-1B-it | 1.00B | 1.29 | +11.4 | +8.7 |
| gemma-3-1b-it | 1.00B | 1.29 | +14.3 | +10.4 |
| sarvam-1 | 2.53B | 1.461 | +19.8 | +35.2 |

Spearman across 14 models: tokenizer ratio vs gap ρ = 0.57 (p = 0.032); vs high-risk recall drop ρ = 0.19 (p = 0.517); model size vs gap ρ = -0.11 (p = 0.702).

| dialect | draft distance: chrF++ vs Standard seed (lower = farther) | mean M-LoRA F1 across models | models where it is the worst dialect |
|---|---|---|---|
| Chittagonian | 41.1 | 79.0 | 13 / 14 |
| Sylheti | 52.4 | 85.9 | 0 / 14 |
| Noakhailla | 54.5 | 84.5 | 0 / 14 |
| Barishali | 55.0 | 84.6 | 1 / 14 |
| Mymensinghia | 65.2 | 89.5 | 0 / 14 |

Spearman across the 5 dialects: draft distance vs mean M-LoRA F1 ρ = 0.70 (p = 0.188; n = 5, indicative only).
