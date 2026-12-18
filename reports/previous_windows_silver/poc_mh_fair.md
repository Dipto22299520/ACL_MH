# Label-bias-free view of the proof of concept

Generated 2026-11-11T11:26:09+00:00 by `python -m src.poc.mh_fair` from the saved option scores (no new model runs).

* **Calibrated F1**: each model's lean towards a risk label (mean probability over its own test items, no gold labels) is divided out before choosing the label. Chance = 33.3.
* **Triplet test**: each situation exists at low, mid and high risk. Riskiness = log P(high) − log P(low). **Pairs in order**: share of the 3 pairs per triplet where the riskier message scores higher (chance 50). **Triplets fully in order**: all 3 in order (chance 16.7). A constant lean towards one label cannot pass or fail it.
* Std = Standard; dia = mean of the 5 dialects. CIs: paired bootstrap over the 67 triplets.

## Average over models

| system | models | raw F1 Std / dia | calibrated F1 Std / dia | pairs in order Std / dia | triplets fully in order Std / dia |
|---|---|---|---|---|---|
| zero-shot | 14 | 33.4 / 28.1 | 48.4 / 42.1 | 77.4 / 70.5 | 48.3 / 38.8 |
| D (Vashantor only, no mental health) | 14 | 31.7 / 29.8 | 46.5 / 40.5 | 72.5 / 69.0 | 40.2 / 37.0 |
| M (mental health, Standard) | 14 | 95.7 / 84.7 | 95.9 / 85.8 | 97.6 / 93.3 | 93.0 / 81.3 |
| D→M (Vashantor, then mental health on Standard) | 14 | 95.6 / 89.6 | 95.6 / 90.4 | 97.7 / 95.8 | 93.1 / 88.2 |
| control→M (Vashantor Standard→Standard copy, then mental health) | 14 | 94.5 / 79.6 | 94.8 / 81.5 | 97.1 / 92.3 | 91.7 / 78.9 |
| M re-run, raw dialect (pair for D translates → M) | 14 | 95.5 / 85.0 | 95.7 / 86.1 | 97.4 / 93.3 | 92.4 / 81.2 |
| D translates → M answers | 14 | 95.5 / 88.2 | 95.8 / 88.7 | 97.4 / 94.3 | 92.4 / 84.2 |
| M-dia (mental health, dialect text) | 14 | 90.8 / 91.7 | 90.9 / 92.1 | 95.5 / 94.5 | 87.3 / 85.1 |
| M-both (mental health, Standard + dialect) | 14 | 95.4 / 93.7 | 95.8 / 94.0 | 97.2 / 96.6 | 91.7 / 90.8 |

## Per model: triplet test (pairs in order, Std / dia) and calibrated F1 (Std / dia)

| model | zero-shot | D (Vashantor only, no mental health) | M (mental health, Standard) | D→M (Vashantor, then mental health on Standard) | control→M (Vashantor Standard→Standard copy, then mental health) | M re-run, raw dialect (pair for D translates → M) | D translates → M answers | M-dia (mental health, dialect text) | M-both (mental health, Standard + dialect) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 68 / 55 · F1 44 / 38 | 61 / 59 · F1 41 / 37 | 98 / 94 · F1 94 / 84 | 96 / 93 · F1 88 / 83 | 99 / 91 · F1 91 / 79 | 98 / 94 · F1 93 / 83 | 98 / 93 · F1 92 / 86 | 92 / 92 · F1 84 / 85 | 94 / 94 · F1 86 / 88 |
| Qwen3.5-0.8B | 77 / 67 · F1 50 / 43 | 77 / 74 · F1 44 / 46 | 99 / 93 · F1 99 / 91 | 99 / 96 · F1 97 / 94 | 99 / 92 · F1 94 / 74 | 97 / 93 · F1 98 / 92 | 97 / 94 · F1 98 / 95 | 96 / 96 · F1 97 / 94 | 99 / 99 · F1 99 / 96 |
| gemma-3-1b-it | 84 / 72 · F1 27 / 23 | 78 / 70 · F1 44 / 32 | 99 / 91 · F1 95 / 80 | 100 / 97 · F1 98 / 91 | 98 / 88 · F1 97 / 75 | 99 / 91 · F1 95 / 80 | 99 / 93 · F1 95 / 85 | 99 / 95 · F1 93 / 92 | 99 / 95 · F1 97 / 93 |
| TigerLLM-1B-it | 79 / 71 · F1 48 / 39 | 81 / 77 · F1 61 / 54 | 99 / 94 · F1 98 / 86 | 99 / 98 · F1 97 / 92 | 99 / 93 · F1 96 / 83 | 99 / 94 · F1 98 / 86 | 99 / 95 · F1 98 / 88 | 100 / 98 · F1 95 / 95 | 100 / 98 · F1 98 / 95 |
| BanglaLLama-3.2-1b-instruct-merged | 67 / 65 · F1 47 / 46 | 64 / 61 · F1 41 / 34 | 99 / 95 · F1 97 / 90 | 99 / 97 · F1 98 / 93 | 98 / 96 · F1 97 / 91 | 99 / 95 · F1 97 / 91 | 99 / 95 · F1 97 / 90 | 99 / 98 · F1 96 / 94 | 99 / 98 · F1 98 / 94 |
| Llama-3.2-1B-Instruct | 79 / 64 · F1 54 / 44 | 68 / 61 · F1 44 / 38 | 100 / 96 · F1 97 / 87 | 100 / 98 · F1 97 / 91 | 98 / 95 · F1 96 / 85 | 99 / 96 · F1 97 / 87 | 99 / 95 · F1 97 / 85 | 98 / 99 · F1 96 / 94 | 99 / 99 · F1 98 / 94 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 56 / 58 · F1 30 / 30 | 27 / 38 · F1 24 / 22 | 92 / 86 · F1 90 / 74 | 95 / 91 · F1 91 / 77 | 83 / 76 · F1 79 / 43 | 92 / 86 · F1 90 / 74 | 92 / 90 · F1 90 / 86 | 80 / 75 · F1 59 / 76 | 88 / 87 · F1 86 / 87 |
| Qwen3-1.7B | 93 / 85 · F1 43 / 41 | 88 / 85 · F1 44 / 39 | 100 / 95 · F1 93 / 88 | 100 / 96 · F1 94 / 87 | 99 / 93 · F1 93 / 87 | 100 / 95 · F1 94 / 87 | 100 / 95 · F1 94 / 86 | 98 / 95 · F1 93 / 91 | 99 / 97 · F1 94 / 93 |
| Qwen3.5-2B | 86 / 80 · F1 65 / 56 | 84 / 83 · F1 65 / 61 | 100 / 95 · F1 99 / 90 | 98 / 98 · F1 98 / 96 | 99 / 95 · F1 99 / 91 | 99 / 94 · F1 98 / 91 | 99 / 96 · F1 98 / 93 | 98 / 97 · F1 98 / 97 | 100 / 98 · F1 98 / 97 |
| sarvam-1 | 85 / 77 · F1 54 / 50 | 75 / 65 · F1 39 / 29 | 99 / 95 · F1 98 / 81 | 98 / 97 · F1 99 / 89 | 100 / 96 · F1 99 / 80 | 99 / 95 · F1 98 / 82 | 99 / 97 · F1 98 / 90 | 98 / 98 · F1 83 / 94 | 99 / 99 · F1 98 / 96 |
| gemma-2-2b-it | 87 / 83 · F1 50 / 43 | 87 / 86 · F1 33 / 31 | 98 / 95 · F1 97 / 91 | 99 / 96 · F1 97 / 95 | 98 / 94 · F1 98 / 91 | 98 / 95 · F1 97 / 91 | 98 / 97 · F1 97 / 93 | 98 / 98 · F1 97 / 96 | 97 / 98 · F1 98 / 97 |
| Qwen2.5-3B-Instruct | 85 / 79 · F1 62 / 56 | 86 / 82 · F1 72 / 69 | 100 / 95 · F1 96 / 83 | 99 / 98 · F1 95 / 92 | 99 / 96 · F1 98 / 87 | 99 / 95 · F1 95 / 85 | 99 / 94 · F1 95 / 87 | 98 / 98 · F1 97 / 94 | 99 / 99 · F1 99 / 96 |
| Llama-3.2-3B-Instruct | 87 / 77 · F1 68 / 52 | 84 / 85 · F1 63 / 56 | 98 / 95 · F1 97 / 89 | 99 / 98 · F1 97 / 96 | 98 / 95 · F1 95 / 90 | 99 / 96 · F1 96 / 88 | 99 / 96 · F1 96 / 90 | 98 / 98 · F1 97 / 96 | 99 / 99 · F1 97 / 97 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 53 / 54 · F1 35 / 29 | 56 / 41 · F1 34 / 19 | 90 / 87 · F1 96 / 88 | 90 / 90 · F1 94 / 91 | 95 / 92 · F1 98 / 85 | 90 / 86 · F1 96 / 88 | 90 / 90 · F1 96 / 89 | 87 / 88 · F1 91 / 92 | 92 / 93 · F1 97 / 94 |

## Key comparisons on the triplet test (pairs in order, percentage points, 95% CI)

| model | D − zero-shot, dialect | D − zero-shot, Standard | M: Standard − dialect (the gap) | D→M − M, dialect | control→M − M, dialect | D→M − control→M, dialect | M on D's translation − M on raw dialect |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | +3.6 [-0.9, +8.3] | -7.5 [-15.4, +0.5] | +3.8 [+2.1, +5.8] | -1.0 [-4.0, +2.2] | -3.0 [-6.2, +0.7] | +2.0 [-1.2, +5.1] | -1.0 [-3.4, +1.7] |
| Qwen3.5-0.8B | +7.2 [+3.0, +11.1] | +0.5 [-3.5, +4.5] | +5.1 [+2.8, +7.9] | +2.5 [+0.4, +4.8] | -1.3 [-4.3, +1.7] | +3.9 [+1.1, +6.9] | +1.1 [-0.3, +2.6] |
| gemma-3-1b-it | -2.0 [-5.8, +1.7] | -5.5 [-10.4, -0.7] | +7.8 [+5.2, +10.5] | +6.1 [+3.9, +8.3] | -3.0 [-6.0, -0.0] | +9.1 [+6.0, +12.3] | +2.1 [-0.2, +4.7] |
| TigerLLM-1B-it | +6.2 [+2.8, +9.8] | +2.0 [-2.5, +6.0] | +4.5 [+2.9, +6.2] | +3.1 [+1.3, +5.0] | -1.0 [-3.6, +1.3] | +4.2 [+1.8, +6.6] | +0.5 [-1.5, +2.4] |
| BanglaLLama-3.2-1b-instruct-merged | -4.4 [-10.9, +1.9] | -3.5 [-10.0, +3.5] | +3.9 [+2.2, +5.7] | +2.1 [+0.1, +3.9] | +1.3 [-0.6, +3.4] | +0.8 [-0.9, +2.5] | -0.6 [-2.5, +1.1] |
| Llama-3.2-1B-Instruct | -3.3 [-8.8, +1.4] | -10.9 [-16.9, -5.0] | +3.3 [+2.0, +4.7] | +1.6 [+0.1, +3.2] | -1.1 [-3.0, +0.7] | +2.8 [+0.9, +4.7] | -1.2 [-3.3, +0.8] |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | -20.0 [-29.2, -11.4] | -28.9 [-39.3, -18.4] | +5.8 [+2.7, +9.0] | +4.8 [+0.7, +8.8] | -10.1 [-13.3, -6.7] | +14.9 [+11.3, +18.5] | +4.2 [+1.5, +7.1] |
| Qwen3-1.7B | -0.3 [-3.3, +2.8] | -5.0 [-9.0, -1.0] | +4.4 [+2.5, +6.7] | +0.8 [-1.1, +2.9] | -2.2 [-4.5, -0.1] | +3.1 [+1.6, +4.9] | -0.4 [-2.0, +1.2] |
| Qwen3.5-2B | +2.6 [-0.8, +5.8] | -2.0 [-6.0, +2.0] | +4.9 [+3.0, +6.9] | +3.4 [+1.1, +5.6] | +0.3 [-2.6, +3.0] | +3.1 [+0.5, +5.8] | +1.7 [-0.2, +3.6] |
| sarvam-1 | -12.2 [-16.6, -7.9] | -10.0 [-15.4, -4.5] | +3.4 [+1.8, +5.4] | +1.6 [-0.0, +3.2] | +0.4 [-1.0, +2.0] | +1.1 [-0.6, +2.9] | +2.3 [+0.5, +4.4] |
| gemma-2-2b-it | +3.4 [+1.1, +5.6] | -0.0 [-2.5, +2.5] | +2.6 [+0.5, +4.7] | +0.7 [-1.6, +2.6] | -1.1 [-3.3, +1.2] | +1.8 [-0.9, +4.4] | +1.6 [-0.0, +3.3] |
| Qwen2.5-3B-Instruct | +3.1 [+0.2, +5.9] | +1.0 [-3.0, +5.5] | +4.4 [+2.9, +5.9] | +2.8 [+1.0, +4.4] | +1.0 [-1.1, +3.1] | +1.8 [-0.0, +3.7] | -0.8 [-3.2, +1.4] |
| Llama-3.2-3B-Instruct | +8.8 [+4.9, +12.2] | -3.0 [-7.0, +1.0] | +3.4 [+1.4, +5.4] | +3.6 [+2.0, +5.3] | +0.8 [-0.5, +2.3] | +2.8 [+0.9, +4.8] | +0.6 [-1.1, +2.4] |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | -13.2 [-20.8, -5.8] | +3.5 [-9.0, +15.4] | +3.2 [-0.2, +6.4] | +3.4 [+0.6, +6.0] | +5.6 [+2.4, +8.6] | -2.2 [-5.4, +1.0] | +4.0 [+1.9, +6.3] |

* D − zero-shot, dialect: mean -1.5; CI above 0 in 5 of 14 models, below 0 in 3.
* D − zero-shot, Standard: mean -4.9; CI above 0 in 0 of 14 models, below 0 in 5.
* M: Standard − dialect (the gap): mean +4.3; CI above 0 in 13 of 14 models, below 0 in 0.
* D→M − M, dialect: mean +2.5; CI above 0 in 10 of 14 models, below 0 in 0.
* control→M − M, dialect: mean -1.0; CI above 0 in 1 of 14 models, below 0 in 3.
* D→M − control→M, dialect: mean +3.5; CI above 0 in 8 of 14 models, below 0 in 0.
* M on D's translation − M on raw dialect: mean +1.0; CI above 0 in 3 of 14 models, below 0 in 0.

## D's translations: closer to the Standard original than the raw dialect?

chrF++ against the Standard seed each dialect draft was made from (higher = closer to Standard).

| model | raw dialect draft | D's translation | change |
|---|---|---|---|
| Qwen3-0.6B | 53.7 | 65.6 | +11.9 |
| Qwen3.5-0.8B | 53.7 | 65.4 | +11.8 |
| gemma-3-1b-it | 53.7 | 58.2 | +4.6 |
| TigerLLM-1B-it | 53.7 | 59.0 | +5.3 |
| BanglaLLama-3.2-1b-instruct-merged | 53.7 | 64.6 | +11.0 |
| Llama-3.2-1B-Instruct | 53.7 | 64.9 | +11.3 |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | 53.7 | 57.9 | +4.2 |
| Qwen3-1.7B | 53.7 | 66.1 | +12.4 |
| Qwen3.5-2B | 53.7 | 67.4 | +13.8 |
| sarvam-1 | 53.7 | 63.2 | +9.6 |
| gemma-2-2b-it | 53.7 | 64.0 | +10.4 |
| Qwen2.5-3B-Instruct | 53.7 | 65.7 | +12.0 |
| Llama-3.2-3B-Instruct | 53.7 | 68.3 | +14.7 |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | 53.7 | 62.9 | +9.2 |
