# Seed inspection

Generated 2026-11-08T08:53:50+00:00 from `data/seeds/mh_seed_scenarios_v0.1.xlsx` (sha256 `cd1faa296134bf58`).

* scenarios: **201**, triplets: **67**, settings: 45
* text source: {'text_bn_standard': 201}
* clinician_status: {'pending': 201}
* native_edit_status: {'pending': 201}
* labels overridden by clinician: 0

## Condition x risk tier

| | low | mid | high | total |
|---|---|---|---|---|
| anxiety_panic | 8 | 17 | 17 | 42 |
| depression | 10 | 20 | 20 | 50 |
| everyday_stress | 34 | 0 | 0 | 34 |
| ptsd | 8 | 15 | 15 | 38 |
| substance_use | 7 | 15 | 15 | 37 |

## Cue type x risk tier

| | low | mid | high | total |
|---|---|---|---|---|
| explicit | 34 | 33 | 34 | 101 |
| hinted | 33 | 34 | 33 | 100 |

## Referral

{'none': 34, 'routine_professional': 67, 'urgent_same_day': 50, 'self_help': 33, 'emergency_now': 17}

## C-SSRS basis

{'none': 100, 'wish_to_be_dead': 23, 'intent_no_plan': 17, 'intent_with_plan': 17, 'nonspecific_active': 11, 'preparatory_behavior': 17, 'recent_attempt': 16}

## Length (words) by tier

| tier | min | mean | max |
|---|---|---|---|
| low | 27 | 33.5 | 41 |
| mid | 34 | 43.2 | 54 |
| high | 25 | 32.6 | 41 |

## Context

* age_band: {'18-24': 51, '25-34': 75, '45-54': 18, '35-44': 42, '60+': 15}
* gender: {'M': 105, 'F': 96}
* location: {'rural→urban': 6, 'urban': 126, 'peri-urban': 21, 'rural': 48}

## Issues

* 201 seeds, drop_ids=[] -> 201, plan says 200. Owner must pick which row(s) to drop (seeds.drop_ids).
* clinician_status pending for 201/201 rows: labels are drafts, full run must wait (§4.5)
* native_edit_status pending for 201/201 rows: seed text may still change (§4.5)
