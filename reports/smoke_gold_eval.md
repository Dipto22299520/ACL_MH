# Gold check: Standard vs silver draft vs native-corrected text, same scenarios

Generated 2026-11-22T12:45:14+00:00 by `python -m src.mech.gold_eval`. Pre-registration: reports/gold_prereg.md. 91 gold versions (5 dialect × corrector groups, 34 scenarios). Pooled = mean over models; 95% CI from 1000 bootstrap resamples of scenarios. Bold = CI excludes 0. Ranking = across-item pair accuracy (chance 50).

| group | gold versions |
|---|---|
| chittagong / p1 | 19 |
| chittagong / p2 | 20 |
| noakhali / p2 | 15 |
| sylhet / p1 | 19 |
| sylhet / p2 | 18 |

## Primary: risk-tier accuracy, gold − silver (pooled over models)

| reader | models | accuracy Std / silver / gold | **gold − silver** | gap Std − silver | gap Std − gold | ranking Std / silver / gold | ranking gold − silver | high-risk recall Std / silver / gold | recall gold − silver |
|---|---|---|---|---|---|---|---|---|---|
| M | 1 | 97.8 / 81.3 / 74.7 | -6.6 [-15.6, +2.9] | **+16.5 [+6.5, +28.9]** | **+23.1 [+13.3, +33.0]** | 97.4 / 89.1 / 79.0 | **-10.1 [-20.0, -1.8]** | 91.7 / 54.2 / 41.7 | -12.5 [-25.0, +0.0] |
| probe (Standard-trained) | 1 | 100.0 / 83.5 / 76.9 | -6.6 [-15.5, +3.4] | **+16.5 [+6.7, +27.3]** | **+23.1 [+12.6, +34.4]** | 95.8 / 87.3 / 85.6 | -1.7 [-7.6, +4.7] | 100.0 / 75.0 / 58.3 | -16.7 [-37.5, +4.4] |
| probe (silver-dialect-trained) | 1 | 100.0 / 95.6 / 89.0 | **-6.6 [-12.1, -2.1]** | +4.4 [+0.0, +8.9] | **+11.0 [+2.4, +18.8]** | 97.8 / 93.0 / 87.1 | -5.9 [-12.6, +0.0] | 100.0 / 100.0 / 95.8 | -4.2 [-13.0, +0.0] |

## Per dialect: accuracy gold − silver (pooled over models; descriptive)

| reader | chittagong | noakhali | sylhet |
|---|---|---|---|
| M | 84.6 → 71.8 (-12.8 [-28.1, +6.3]) | 80.0 → 73.3 (-6.7 [-20.0, +0.0]) | 78.4 → 78.4 (+0.0 [-6.9, +7.4]) |
| probe (Standard-trained) | 69.2 → 61.5 (-7.7 [-29.2, +15.2]) | 93.3 → 86.7 (-6.7 [-27.3, +15.4]) | 94.6 → 89.2 (-5.4 [-12.8, +0.0]) |
| probe (silver-dialect-trained) | 94.9 → 76.9 (**-17.9 [-33.4, -4.8]**) | 86.7 → 93.3 (+6.7 [+0.0, +21.4]) | 100.0 → 100.0 (+0.0 [+0.0, +0.0]) |

## By cue type: accuracy gold − silver (descriptive)

| reader | explicit | hinted |
|---|---|---|
| M | 84.3 → 76.5 (-7.8 [-20.0, +4.4]) | 77.5 → 72.5 (-5.0 [-18.9, +9.4]) |
| probe (Standard-trained) | 86.3 → 78.4 (-7.8 [-19.2, +5.6]) | 80.0 → 75.0 (-5.0 [-20.9, +10.0]) |
| probe (silver-dialect-trained) | 96.1 → 88.2 (-7.8 [-15.2, +0.0]) | 95.0 → 90.0 (-5.0 [-11.8, +0.0]) |

## Per model: M accuracy silver → gold

| model | Std | silver | gold | gold − silver |
|---|---|---|---|---|
| Qwen3-0.6B | 97.8 | 81.3 | 74.7 | -6.6 [-15.6, +2.9] |
