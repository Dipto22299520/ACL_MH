# Cue × context swap

Generated 2026-11-18T07:21:07+00:00 by `python -m src.mech.swap report`.

Triplet pair accuracy (chance 50) per cell, averaged over (triplet, dialect) units. Δ = paired difference with a 95% CI from 1000 bootstrap resamples of triplets. SS Standard text; DD dialect draft; SD Standard context + dialect cues; DS dialect context + Standard cues; S0 / D0 cues deleted. F1 = risk-tier macro-F1 pooled over dialects, no recalibration.

## BanglaLLama-3.2-1b-instruct-merged

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 97.5 | 89.2 | 93.6 | 95.7 | 87.9 | 77.8 | 99.0 / 55.4 / 88.1 / 85.8 |
| probe_dia | 328 | 96.4 | 95.2 | 97.2 | 94.5 | 89.1 | 89.1 | 96.5 / 95.0 / 95.6 / 95.6 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+8.2** [+5.2, +11.6] | **+6.5** [+4.2, +9.1] | **+4.4** [+2.1, +6.7] | **-2.6** [-4.6, -0.5] | **+9.6** [+5.1, +15.2] | **+11.4** [+7.5, +15.5] |
| probe_dia | +1.2 [-0.6, +3.1] | -0.7 [-2.0, +0.7] | **+1.9** [+0.7, +3.3] | +0.0 [-1.0, +1.0] | **+7.3** [+3.3, +11.7] | **+6.1** [+3.1, +8.8] |

## Llama-3.2-1B-Instruct

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 98.0 | 89.8 | 93.6 | 96.3 | 89.9 | 82.7 | 99.5 / 67.2 / 90.8 / 89.7 |
| probe_dia | 328 | 97.0 | 95.4 | 96.3 | 96.3 | 89.8 | 88.0 | 96.0 / 95.8 / 95.4 / 96.2 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+8.1** [+5.2, +11.0] | **+6.5** [+3.9, +9.1] | **+3.8** [+1.0, +6.4] | -2.1 [-4.4, +0.4] | **+8.0** [+3.9, +12.9] | **+7.1** [+4.1, +10.1] |
| probe_dia | +1.5 [-0.2, +3.4] | +0.9 [-0.6, +2.6] | +0.9 [-0.7, +2.7] | -0.3 [-2.2, +1.4] | **+7.1** [+3.5, +11.2] | **+7.4** [+4.4, +10.5] |

## Llama-3.2-3B-Instruct

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 99.5 | 95.2 | 98.1 | 97.2 | 95.4 | 89.3 | 100.0 / 87.8 / 97.6 / 94.7 |
| probe_dia | 328 | 99.5 | 97.8 | 99.2 | 97.8 | 94.4 | 91.8 | 98.5 / 97.3 / 97.7 / 98.3 |
| mlora | 328 | 98.5 | 95.6 | 98.1 | 97.2 | 90.4 | 84.7 | 94.6 / 86.7 / 93.0 / 88.4 |
| vthenm | 328 | 99.0 | 98.4 | 98.2 | 98.9 | 93.4 | 91.0 | 97.5 / 97.2 / 97.8 / 97.3 |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+4.3** [+2.2, +6.3] | **+1.9** [+0.7, +3.5] | **+2.8** [+1.1, +4.6] | -0.5 [-1.7, +0.6] | **+4.1** [+1.5, +7.5] | **+5.9** [+3.0, +9.0] |
| probe_dia | **+1.7** [+0.5, +3.2] | +0.0 [-0.6, +0.6] | **+1.4** [+0.3, +2.8] | +0.3 [-0.5, +1.4] | **+5.1** [+2.0, +8.6] | **+6.0** [+3.7, +8.4] |
| mlora | **+2.9** [+1.2, +4.7] | **+1.6** [+0.4, +3.0] | **+2.5** [+1.1, +4.0] | -1.2 [-2.8, +0.4] | **+8.0** [+4.8, +11.3] | **+10.9** [+8.5, +13.4] |
| vthenm | +0.6 [-0.9, +2.1] | +0.5 [-0.6, +1.6] | -0.2 [-1.1, +0.6] | +0.3 [-0.9, +1.5] | **+5.5** [+2.8, +8.9] | **+7.4** [+5.0, +10.1] |

## Qwen2.5-3B-Instruct

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 100.0 | 96.3 | 97.4 | 98.3 | 92.6 | 85.8 | 99.5 / 86.1 / 96.6 / 95.8 |
| probe_dia | 328 | 98.5 | 97.7 | 98.6 | 98.2 | 94.6 | 91.6 | 98.5 / 97.8 / 98.3 / 98.5 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.7** [+2.2, +5.1] | **+1.9** [+1.0, +2.9] | +1.0 [-1.1, +2.8] | +0.7 [-0.9, +2.6] | **+7.4** [+3.5, +12.6] | **+10.6** [+7.3, +14.2] |
| probe_dia | +0.8 [-0.6, +2.0] | +0.5 [-0.0, +1.1] | +0.9 [-0.2, +2.0] | -0.6 [-1.4, +0.3] | **+3.9** [+1.5, +6.6] | **+6.1** [+3.4, +9.2] |

## Qwen3-0.6B

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 98.5 | 92.2 | 96.3 | 95.7 | 92.2 | 84.3 | 99.0 / 86.9 / 93.7 / 95.4 |
| probe_dia | 328 | 97.6 | 96.2 | 97.2 | 95.8 | 91.9 | 89.5 | 98.0 / 95.6 / 97.3 / 95.9 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+6.3** [+4.1, +8.4] | **+3.6** [+1.8, +5.4] | **+4.2** [+1.8, +6.3] | -1.4 [-3.3, +0.3] | **+6.3** [+2.4, +11.0] | **+7.8** [+5.2, +10.8] |
| probe_dia | +1.3 [-0.7, +3.4] | -0.4 [-1.9, +1.3] | +0.9 [-0.5, +2.5] | +0.8 [-0.7, +2.3] | **+5.7** [+3.0, +8.9] | **+6.7** [+4.2, +9.5] |

## Qwen3-1.7B

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 99.5 | 96.1 | 98.1 | 97.7 | 95.0 | 88.0 | 100.0 / 91.7 / 97.2 / 97.4 |
| probe_dia | 328 | 99.0 | 98.0 | 98.3 | 98.3 | 92.7 | 91.9 | 98.0 / 96.4 / 97.4 / 97.2 |
| mlora | 328 | 100.0 | 95.3 | 97.3 | 98.1 | 88.1 | 83.7 | 94.0 / 87.6 / 91.3 / 91.0 |
| vthenm | 328 | 99.5 | 96.0 | 97.3 | 98.5 | 89.2 | 86.1 | 93.0 / 86.8 / 89.7 / 92.6 |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.4** [+2.0, +4.8] | **+1.5** [+0.6, +2.6] | **+1.9** [+0.6, +3.5] | -0.1 [-1.2, +1.1] | **+4.5** [+1.5, +7.5] | **+8.1** [+5.3, +11.3] |
| probe_dia | **+1.0** [+0.1, +2.1] | +0.3 [-0.3, +1.0] | +0.3 [-1.0, +1.5] | +0.4 [-0.4, +1.4] | **+6.3** [+3.4, +9.6] | **+6.1** [+3.7, +8.6] |
| mlora | **+4.7** [+3.0, +6.6] | **+2.7** [+1.2, +4.5] | **+1.9** [+0.5, +3.6] | +0.0 [-1.7, +1.8] | **+11.9** [+8.3, +15.6] | **+11.6** [+8.4, +14.8] |
| vthenm | **+3.5** [+1.9, +5.4] | **+2.5** [+1.2, +4.0] | **+1.3** [+0.4, +2.2] | -0.3 [-1.2, +0.7] | **+10.3** [+6.7, +14.0] | **+9.9** [+6.4, +13.9] |

## Qwen3.5-0.8B

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 98.5 | 93.1 | 96.8 | 97.4 | 94.5 | 87.8 | 100.0 / 72.5 / 94.4 / 88.7 |
| probe_dia | 328 | 98.0 | 96.6 | 97.5 | 96.4 | 92.2 | 92.1 | 97.5 / 97.2 / 97.5 / 97.2 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+5.4** [+2.9, +7.7] | **+4.3** [+2.7, +5.8] | **+3.8** [+1.4, +6.0] | **-2.6** [-4.5, -0.8] | **+4.0** [+1.4, +6.6] | **+5.3** [+2.5, +8.2] |
| probe_dia | +1.3 [-0.7, +3.4] | -0.2 [-1.2, +0.8] | +0.8 [-0.6, +2.4] | +0.7 [-0.6, +2.3] | **+5.8** [+2.3, +9.7] | **+4.6** [+1.8, +7.8] |

## Qwen3.5-2B

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 100.0 | 96.5 | 99.0 | 98.0 | 97.0 | 90.5 | 100.0 / 82.0 / 96.3 / 94.5 |
| probe_dia | 328 | 98.0 | 98.4 | 98.7 | 98.6 | 93.5 | 93.1 | 98.5 / 98.4 / 99.4 / 98.7 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.5** [+2.0, +5.2] | +1.4 [-0.1, +3.0] | **+2.4** [+0.6, +4.3] | -0.4 [-2.0, +1.3] | **+3.0** [+1.0, +5.5] | **+6.0** [+3.1, +9.3] |
| probe_dia | -0.4 [-1.9, +1.0] | +0.2 [-0.2, +0.7] | +0.3 [-1.0, +1.9] | -0.9 [-2.6, +0.5] | **+4.5** [+1.4, +8.0] | **+5.3** [+3.1, +7.7] |

## TigerLLM-1B-it

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 100.0 | 96.4 | 98.6 | 98.7 | 98.5 | 90.4 | 100.0 / 84.2 / 97.0 / 94.0 |
| probe_dia | 328 | 98.0 | 97.8 | 98.3 | 97.6 | 93.9 | 92.0 | 97.5 / 97.5 / 98.6 / 97.9 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.6** [+2.2, +5.1] | **+2.2** [+1.0, +3.6] | **+2.1** [+0.7, +3.7] | -0.8 [-2.2, +0.6] | +1.5 [+0.0, +3.5] | **+6.0** [+3.5, +8.8] |
| probe_dia | +0.2 [-1.0, +1.4] | -0.2 [-1.6, +0.9] | +0.5 [-0.7, +1.8] | -0.1 [-1.4, +1.4] | **+4.1** [+1.0, +7.7] | **+5.8** [+3.7, +8.3] |

## gemma-2-2b-it

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 99.0 | 96.3 | 98.8 | 97.0 | 96.0 | 88.2 | 99.5 / 90.2 / 97.0 / 94.5 |
| probe_dia | 328 | 99.5 | 98.3 | 99.2 | 98.5 | 95.2 | 93.1 | 98.5 / 95.8 / 98.2 / 96.9 |
| mlora | 328 | 98.0 | 95.5 | 97.5 | 97.7 | 89.8 | 86.4 | 97.0 / 90.1 / 95.9 / 91.9 |
| vthenm | 328 | 98.5 | 96.1 | 98.2 | 97.6 | 93.0 | 91.0 | 97.5 / 94.8 / 96.3 / 96.3 |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+2.6** [+0.8, +4.8] | +0.6 [-0.6, +1.8] | **+2.4** [+1.2, +3.8] | -0.4 [-1.6, +0.8] | **+2.9** [+0.3, +6.1] | **+8.1** [+5.8, +10.6] |
| probe_dia | +1.2 [-0.4, +2.7] | +0.2 [-0.6, +1.0] | +0.9 [-0.1, +2.0] | +0.1 [-0.8, +1.2] | **+4.3** [+1.9, +7.3] | **+5.2** [+3.2, +7.4] |
| mlora | **+2.4** [+0.4, +4.6] | **+2.1** [+0.5, +4.0] | **+1.9** [+0.5, +3.5] | **-1.6** [-3.2, -0.3] | **+8.2** [+3.5, +13.1] | **+9.1** [+6.4, +11.8] |
| vthenm | **+2.3** [+0.6, +4.6] | **+1.4** [+0.1, +2.9] | **+2.0** [+0.8, +3.5] | **-1.1** [-2.2, -0.2] | **+5.5** [+2.0, +9.0] | **+5.2** [+2.4, +8.3] |

## gemma-3-1b-it

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 99.5 | 94.1 | 97.9 | 97.7 | 99.0 | 87.8 | 99.5 / 79.5 / 95.7 / 94.5 |
| probe_dia | 328 | 99.5 | 96.6 | 98.4 | 97.4 | 94.5 | 90.5 | 99.0 / 95.6 / 97.4 / 96.4 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+5.4** [+3.6, +7.2] | **+3.6** [+2.2, +4.9] | **+3.8** [+2.1, +5.5] | **-1.9** [-3.6, -0.4] | +0.5 [-1.0, +2.5] | **+6.3** [+3.8, +9.0] |
| probe_dia | **+2.8** [+1.7, +4.3] | +0.7 [-0.5, +1.9] | **+1.7** [+0.2, +3.2] | +0.4 [-0.9, +2.2] | **+5.0** [+2.4, +7.8] | **+6.1** [+4.0, +8.4] |

## sarvam-1

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 100.0 | 96.8 | 99.1 | 98.4 | 98.0 | 90.9 | 100.0 / 72.6 / 93.8 / 91.4 |
| probe_dia | 328 | 99.1 | 98.3 | 99.1 | 98.5 | 95.0 | 91.0 | 99.0 / 97.8 / 98.1 / 98.5 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.2** [+1.6, +4.8] | **+1.5** [+0.3, +2.8] | **+2.2** [+0.3, +3.9] | -0.6 [-2.0, +1.2] | **+2.0** [+0.5, +4.1] | **+6.0** [+4.0, +8.3] |
| probe_dia | +0.8 [-0.2, +1.6] | +0.2 [-0.6, +1.0] | **+0.8** [+0.2, +1.4] | -0.2 [-1.4, +0.9] | **+4.1** [+1.5, +7.0] | **+7.3** [+4.5, +10.4] |

## titulm-llama-3.2-1b-v2.0-Instruct-v1.0

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 99.5 | 96.5 | 97.8 | 98.2 | 95.6 | 93.2 | 100.0 / 87.4 / 97.6 / 97.0 |
| probe_dia | 328 | 99.1 | 98.3 | 98.9 | 98.6 | 94.9 | 93.7 | 98.0 / 98.1 / 98.3 / 98.7 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+2.9** [+1.4, +4.8] | **+1.6** [+0.3, +3.4] | +1.2 [-0.3, +2.5] | +0.1 [-1.1, +1.4] | **+3.9** [+1.3, +7.1] | **+3.4** [+1.4, +5.4] |
| probe_dia | +0.8 [-0.9, +2.5] | +0.3 [-0.5, +1.1] | +0.6 [-0.3, +1.6] | -0.1 [-1.7, +1.4] | **+4.2** [+1.3, +7.5] | **+4.6** [+2.5, +6.6] |

## titulm-llama-3.2-3b-v2.0-Instruct-v1.0

| reader | units | SS | DD | SD | DS | S0 | D0 | F1 SS / DD / SD / DS |
|---|---|---|---|---|---|---|---|---|
| probe_std | 328 | 100.0 | 96.5 | 98.6 | 98.9 | 96.6 | 92.6 | 100.0 / 79.3 / 96.7 / 94.2 |
| probe_dia | 328 | 98.5 | 98.9 | 98.8 | 98.7 | 92.1 | 93.7 | 98.5 / 97.0 / 99.0 / 98.6 |
| mlora | not run | | | | | | | |
| vthenm | not run | | | | | | | |

| reader | gap SS−DD | Std cues into dialect DS−DD | Std context around dialect cues SD−DD | interaction SS−SD−DS+DD | cue deletion Std SS−S0 | cue deletion dialect DD−D0 |
|---|---|---|---|---|---|---|
| probe_std | **+3.5** [+2.0, +5.4] | **+2.3** [+1.2, +4.0] | **+2.0** [+0.8, +3.5] | -0.9 [-2.2, +0.2] | **+3.4** [+0.5, +7.6] | **+4.0** [+1.8, +6.3] |
| probe_dia | -0.4 [-2.0, +0.8] | -0.2 [-1.4, +0.8] | -0.1 [-0.9, +0.6] | -0.1 [-0.6, +0.4] | **+6.4** [+2.9, +10.2] | **+5.2** [+2.6, +8.1] |

