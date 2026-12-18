# Vashantor: BanglaT5 base vs Gemini 3.1 Flash-Lite across dialects

Generated 2026-11-08T17:07:55+00:00. Test set per dialect: 375 pairs. chrF++ / BLEU / ROUGE-L (x100). Floor = the source sentence returned unchanged; **bold** = chrF++ gain over that floor, which is the fair way to compare across dialects (they differ a lot in how close they are to Standard). Gap = gemini-3.1-flash-lite_k8 − banglat5 chrF++, paired bootstrap 95% CI.

## Standard → dialect (drafting direction)

| dialect | floor | banglat5 | gemini-3.1-flash-lite_k8 | gap (chrF++) |
|---|---|---|---|---|
| Chittagonian | 26.1 / 2.5 / 20.0 | 40.5 (**+14.4**) / 9.7 / 35.5 | 37.2 (**+11.0**) / 6.1 / 30.3 | -3.3 [-4.9, -2.0] |
| Noakhailla | 34.4 / 5.6 / 30.5 | 48.7 (**+14.3**) / 15.6 / 48.3 | 47.8 (**+13.4**) / 14.9 / 46.0 | -0.9 [-2.1, +0.3] |
| Sylheti | 47.0 / 15.2 / 45.8 | 44.9 (**-2.2**) / 13.9 / 43.2 | 45.7 (**-1.3**) / 12.9 / 43.6 | +0.9 [-0.3, +2.1] |
| Barishali | 33.2 / 6.6 / 32.4 | 76.2 (**+42.9**) / 50.3 / 76.1 | 71.5 (**+38.2**) / 41.5 / 70.8 | -4.7 [-6.3, -3.2] |
| Mymensinghia | 54.7 / 22.4 / 56.4 | 83.3 (**+28.6**) / 64.7 / 84.0 | 79.0 (**+24.3**) / 55.5 / 79.5 | -4.3 [-5.8, -2.8] |

## dialect → Standard

| dialect | floor | banglat5 | gemini-3.1-flash-lite_k8 | gap (chrF++) |
|---|---|---|---|---|
| Chittagonian | 26.4 / 2.4 / 20.0 | 70.2 (**+43.8**) / 47.6 / 72.0 | 76.5 (**+50.2**) / 52.1 / 76.5 | +6.3 [+4.5, +8.2] |
| Noakhailla | 33.9 / 5.6 / 30.5 | 71.8 (**+37.9**) / 49.6 / 73.5 | – | – |
| Sylheti | 47.1 / 15.3 / 45.8 | 76.4 (**+29.3**) / 56.6 / 77.9 | – | – |
| Barishali | 34.2 / 6.7 / 32.4 | 81.4 (**+47.2**) / 63.3 / 83.8 | – | – |
| Mymensinghia | 55.5 / 22.4 / 56.4 | 90.0 (**+34.5**) / 79.5 / 90.6 | – | – |

## Spelling check: candrabindu (ঁ) on the dialect side, % of sentences

| dialect | train | validation | test |
|---|---|---|---|
| Chittagonian | 21.7 | 44.0 | 0.0 |
| Noakhailla | 1.9 | 1.2 | 1.9 |
| Sylheti | 1.4 | 2.0 | 1.1 |
| Barishali | 1.4 | 2.0 | 0.5 |
| Mymensinghia | 2.5 | 3.2 | 4.5 |

## Split consistency: how close is each split's dialect side to Standard? (chrF++ vs its Standard side)

If test is much closer to Standard than train, systems that learned the train-set dialect are penalised for being *more* dialectal than the references (and can score below the floor).

| dialect | train | validation | test | test − train |
|---|---|---|---|---|
| Chittagonian | 24.7 | 22.3 | 26.4 | +1.7 |
| Noakhailla | 40.7 | 33.6 | 33.9 | -6.8 |
| Sylheti | 32.9 | 35.8 | 47.1 | +14.2 ⚠ |
| Barishali | 37.4 | 39.2 | 34.2 | -3.2 |
| Mymensinghia | 59.3 | 54.9 | 55.5 | -3.9 |

## Notes

* BanglaT5 base: full fine-tune per dialect and direction, same recipe everywhere (AdamW, batch 32, max 40 epochs, early stopping on validation chrF++, beam 5, seed 2027).
* Gemini: 8 retrieved train examples per sentence, thinking `medium`, temperature 1.0, prompt mt_v1. Run for Standard → dialect only outside Chittagong (budget decision 2026-11-08).
* Single reference per sentence and unstandardised dialect spelling: absolute scores understate quality; compare systems within a dialect and against the floor.

