# Explicit vs hinted seeds: is the dialect gap larger when risk is hinted?

Generated 2026-11-18T09:21:30+00:00 by `python -m src.mech.cuetype`. Pre-registration: reports/cuedrop_prereg.md (second part). Gap = Standard − mean over 5 dialects. DiD = gap(hinted) − gap(explicit). 95% CI from 1000 paired bootstrap resamples of triplets (same resample for every model); pooled = mean over models. Bold = CI excludes 0. Seeds: 101 explicit, 100 hinted, balanced over risk tiers.

## Pooled over models

| reader | models | F1 Std expl / hint | F1 dia expl / hint | F1 gap explicit | F1 gap hinted | **F1 DiD** | high-risk recall dia expl / hint | recall gap explicit | recall gap hinted | recall DiD | models with F1 DiD > 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M | 14 | 98.6 / 92.9 | 89.4 / 79.8 | **+9.2 [+7.5, +11.3]** | **+13.1 [+10.9, +15.6]** | **+3.9 [+0.5, +7.5]** | 86.6 / 71.4 | **+12.1 [+9.6, +15.2]** | **+18.9 [+15.4, +22.0]** | **+6.7 [+2.1, +10.9]** | 13/14 |
| D→M | 14 | 98.4 / 92.6 | 94.1 / 84.9 | **+4.3 [+3.2, +5.7]** | **+7.7 [+5.7, +9.8]** | **+3.4 [+0.6, +6.3]** | 92.3 / 77.1 | **+7.3 [+5.3, +9.6]** | **+14.5 [+10.2, +18.0]** | **+7.2 [+2.4, +11.5]** | 11/14 |
| probe (Standard-trained) | 14 | 99.9 / 99.6 | 84.5 / 75.2 | **+15.5 [+13.2, +18.1]** | **+24.4 [+20.8, +28.6]** | **+8.9 [+4.0, +14.0]** | 85.3 / 71.0 | **+14.7 [+11.9, +17.4]** | **+28.5 [+22.8, +34.7]** | **+13.8 [+7.8, +20.6]** | 14/14 |
| probe (dialect-trained) | 14 | 99.5 / 96.6 | 98.3 / 95.5 | **+1.2 [+0.5, +2.2]** | **+1.1 [+0.0, +2.2]** | -0.1 [-1.5, +1.2] | 99.3 / 95.0 | +0.3 [+0.0, +0.8] | +0.7 [-1.0, +2.4] | +0.4 [-1.3, +2.2] | 6/14 |

## Post hoc (not pre-registered): after label-free calibration

Each dialect's mean score vector is shifted to the Standard mean (no labels; Standard predictions unchanged; rankings unchanged). Tests whether the hinted excess is only a calibration shift hitting items that sit near the tier boundaries.

| reader | models | F1 Std expl / hint | F1 dia expl / hint | F1 gap explicit | F1 gap hinted | **F1 DiD** | high-risk recall dia expl / hint | recall gap explicit | recall gap hinted | recall DiD | models with F1 DiD > 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M | 14 | 98.6 / 92.9 | 91.2 / 81.8 | **+7.4 [+6.1, +9.1]** | **+11.1 [+9.2, +13.3]** | **+3.7 [+1.1, +6.3]** | 92.5 / 79.8 | **+6.2 [+4.5, +8.3]** | **+10.5 [+7.4, +13.2]** | **+4.3 [+0.3, +7.6]** | 12/14 |
| D→M | 14 | 98.4 / 92.7 | 95.6 / 86.5 | **+2.9 [+2.0, +3.9]** | **+6.2 [+4.6, +7.9]** | **+3.3 [+1.2, +5.5]** | 97.3 / 83.4 | **+2.3 [+1.1, +3.7]** | **+8.4 [+5.1, +11.3]** | **+6.1 [+2.5, +9.2]** | 11/14 |
| probe (Standard-trained) | 14 | 99.9 / 99.6 | 93.6 / 91.1 | **+6.4 [+4.4, +8.7]** | **+8.4 [+6.6, +10.5]** | +2.1 [-0.8, +4.8] | 95.5 / 91.9 | **+4.5 [+2.8, +6.5]** | **+7.7 [+4.6, +11.3]** | +3.1 [-0.3, +6.9] | 12/14 |
| probe (dialect-trained) | 14 | 99.5 / 96.6 | 97.5 / 94.7 | **+2.0 [+1.0, +3.2]** | **+1.8 [+0.9, +2.9]** | -0.2 [-1.8, +1.2] | 98.4 / 93.4 | +1.1 [+0.0, +3.1] | **+2.3 [+0.4, +4.4]** | +1.2 [-1.6, +3.7] | 7/14 |

## Control on identical texts: misread penalty on dialect items

Penalty = dialect F1 of the dialect-trained probe − dialect F1 of the Standard-trained probe, same items, same layer. DiD > 0 = the Standard-trained reader loses more on hinted dialect items than a reader that can read dialect does.

| models | penalty explicit | penalty hinted | DiD |
|---|---|---|---|
| 14 | **+13.8 [+11.5, +16.4]** | **+20.3 [+16.7, +24.5]** | **+6.5 [+1.4, +11.7]** |

## Ranking by pair class (secondary, descriptive)

Triplet pair accuracy gap (Standard − mean dialect) for pairs whose two members are both explicit (34 per variety), both hinted (33), or mixed (134).

| reader | both explicit | both hinted | mixed |
|---|---|---|---|
| M | **+1.4 [+0.8, +2.3]** | **+3.6 [+1.9, +5.5]** | **+5.2 [+4.3, +6.1]** |
| D→M | +0.0 [-0.4, +0.4] | **+1.7 [+0.7, +2.8]** | **+2.3 [+1.4, +3.3]** |
| probe (Standard-trained) | **+2.5 [+1.0, +4.7]** | **+4.1 [+1.9, +6.5]** | **+5.2 [+3.9, +6.5]** |
| probe (dialect-trained) | +0.5 [-0.0, +1.3] | **+2.4 [+1.0, +4.1]** | **+0.7 [+0.1, +1.3]** |

## Per model: F1 DiD

| model | M | D→M | probe (Standard-trained) | probe (dialect-trained) |
|---|---|---|---|---|
| BanglaLLama-3.2-1b-instruct-merged | +0.3 [-5.0, +5.3] | **+5.2 [+1.3, +9.7]** | +1.7 [-7.5, +11.4] | -1.2 [-4.7, +2.3] |
| Llama-3.2-1B-Instruct | +4.8 [-1.2, +10.7] | +3.4 [-1.4, +7.9] | +7.5 [-0.8, +16.5] | **-4.4 [-8.9, -0.1]** |
| Llama-3.2-3B-Instruct | +0.1 [-5.8, +5.3] | -1.2 [-6.4, +2.8] | **+7.9 [+0.8, +15.5]** | -0.8 [-4.0, +2.1] |
| Qwen2.5-3B-Instruct | -0.4 [-7.5, +6.7] | +2.1 [-2.7, +7.2] | +4.8 [-2.4, +11.9] | +0.4 [-1.9, +2.9] |
| Qwen3-0.6B | +7.4 [-0.8, +16.2] | +4.3 [-3.9, +12.4] | +2.1 [-4.5, +8.3] | +1.2 [-1.5, +3.9] |
| Qwen3-1.7B | +4.4 [-2.3, +11.7] | **+7.5 [+1.2, +14.3]** | **+8.4 [+2.8, +14.2]** | +2.6 [-0.3, +5.8] |
| Qwen3.5-0.8B | +4.7 [-0.8, +10.5] | +2.6 [-1.5, +7.0] | **+15.2 [+6.3, +24.7]** | -1.0 [-6.2, +3.8] |
| Qwen3.5-2B | +4.6 [-1.8, +11.2] | -1.6 [-6.2, +2.2] | **+10.6 [+3.0, +17.9]** | -1.4 [-4.1, +1.2] |
| TigerLLM-1B-it | **+8.7 [+3.6, +14.4]** | +1.5 [-3.6, +6.8] | **+16.5 [+9.7, +23.6]** | -1.2 [-4.7, +2.3] |
| gemma-2-2b-it | +4.1 [-1.3, +9.7] | +2.6 [-2.8, +7.4] | **+11.2 [+6.0, +16.7]** | +1.6 [-1.3, +4.8] |
| gemma-3-1b-it | +0.1 [-7.4, +7.1] | +5.1 [-0.6, +10.6] | **+12.1 [+4.3, +19.9]** | +2.2 [-1.4, +6.0] |
| sarvam-1 | +1.8 [-7.8, +11.9] | **+10.0 [+1.7, +18.1]** | **+11.4 [+4.3, +19.9]** | -0.8 [-3.3, +1.4] |
| titulm-llama-3.2-1b-v2.0-Instruct-v1.0 | +9.4 [-2.5, +20.5] | +7.8 [-5.2, +20.4] | **+6.9 [+1.2, +12.6]** | -2.2 [-7.0, +1.7] |
| titulm-llama-3.2-3b-v2.0-Instruct-v1.0 | +4.2 [-2.0, +10.4] | -2.1 [-9.4, +4.9] | **+8.9 [+2.4, +16.0]** | +3.0 [-0.8, +7.1] |

Notes:

- BanglaLLama-3.2-1b-instruct-merged: probe layer L13; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Llama-3.2-1B-Instruct: probe layer L16; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Llama-3.2-3B-Instruct: probe layer L11; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Qwen2.5-3B-Instruct: probe layer L27; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Qwen3-0.6B: probe layer L15; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Qwen3-1.7B: probe layer L13; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Qwen3.5-0.8B: probe layer L10; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- Qwen3.5-2B: probe layer L12; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- TigerLLM-1B-it: probe layer L10; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- gemma-2-2b-it: probe layer L11; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- gemma-3-1b-it: probe layer L10; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- sarvam-1: probe layer L16; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- titulm-llama-3.2-1b-v2.0-Instruct-v1.0: probe layer L9; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
- titulm-llama-3.2-3b-v2.0-Instruct-v1.0: probe layer L12; refit dia probe reproduces 100.0% of saved dialect predictions; M argmax = saved prediction 100.0%; D→M argmax = saved prediction 100.0%
