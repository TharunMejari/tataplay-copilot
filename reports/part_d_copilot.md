# Part D task 5: the Retention Copilot

## Run

| figure | got | reference | match |
|---|---|---|---|
| subscribers in retention_priority.csv | 15 | 15 | yes |
| re-scored probabilities agreeing with the file to 4 decimals | 15 | 15 | yes |
| valid and consistent briefs | 15 | 15 | yes |

Parse attempts per brief: {1: 15}; rate-limited (429) calls recovered by the client: 1 (no reference value in the brief).

| figure | got | reference | match |
|---|---|---|---|
| check passed: schema_valid | 15 | 15 | yes |
| check passed: subscriber_id_matches | 15 | 15 | yes |
| check passed: risk_band_matches | 15 | 15 | yes |
| check passed: policy_source_is_real_file | 15 | 15 | yes |
| check passed: policy_source_is_retention_offers | 15 | 15 | yes |
| check passed: action_follows_rule | 15 | 15 | yes |

Feature rows come from SQL on data/tataplay.db through `features.build_feature_table` (the function Part B trained with); SQLite None values are converted to NaN and dtypes matched to training before scoring. n_failed_6m is also counted with a SQL `COALESCE(SUM(...), 0)` and asserted equal.

## Counts

| figure | got | reference | match |
|---|---|---|---|
| risk_band High | 14 | 13 | **NO** |
| risk_band Medium | 1 | 2 | **NO** |
| risk_band Low | 0 | 0 | yes |
| action: setup call | 4 | 4 | yes |
| action: discount 15% | 4 | 4 | yes |
| action: free add-on | 6 | 5 | **NO** |
| action: no offer | 1 | 2 | **NO** |

| recommended_action | briefs |
|---|---|
| Offer a free add-on pack for 2 months. | 6 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| No retention offer applies; keep monitoring the account. | 1 |

Subscribers within 0.01 of the 0.40 High cut-off: TP01015 (p = 0.4021, High). The counts above follow from this build's own probabilities and the rule.

**Differences from the reference counts (expected, not errors).** The brief's 13 High / 2 Medium and 4 / 4 / 5 / 2 offers are illustrative: they come from the reference random forest, and the brief notes that TP01015 sits on the 0.40 cut-off and may flip to High (14 / 1). Here it does (p = 0.4021), giving 14 High / 1 Medium. The offer counts (4 setup call, 4 discount, 6 free add-on, 1 no offer) also depend on which 15 subscribers this build's Part B model ranks into the priority list and on their tenure and failed-recharge counts. What is graded is consistency: every brief's action matches the rule applied to this build's own probability, tenure and failed recharges (table below).

### Near the cut-off (probability 0.35 to 0.45)

| subscriber_id | probability | band | tenure | failed recharges | action |
|---|---|---|---|---|---|
| TP02317 | 0.4429 | High | 34 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP01548 | 0.3662 | Medium | 34 | 2 | No retention offer applies; keep monitoring the account. |
| TP01015 | 0.4021 | High | 16 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00447 | 0.4435 | High | 1 | 0 | Offer a free add-on pack for 2 months. |

These near-cut-off subscribers (TP01015 is only 0.0021 above 0.40) are why the band and offer counts differ slightly from the brief's reference, since a tiny change in probability between builds moves a subscriber across the 0.40 line and changes their offer, while every brief here still follows the rule for its own probability.

## Per subscriber

| subscriber_id | p | band | tenure | failed | segment | expected (rule) | actual action | source | match |
|---|---|---|---|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium | setup call | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | yes |
| TP02346 | 0.727 | High | 52 | 4 | Premium | setup call | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | yes |
| TP02228 | 0.5828 | High | 22 | 1 | Premium | discount 15% | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | yes |
| TP00923 | 0.5319 | High | 46 | 1 | Premium | discount 15% | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | yes |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP00188 | 0.6572 | High | 38 | 3 | Loyal Mainstream | setup call | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | yes |
| TP02317 | 0.4429 | High | 34 | 2 | Premium | discount 15% | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | yes |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium | no offer | No retention offer applies; keep monitoring the account. | retention_offers_policy.txt | yes |
| TP01015 | 0.4021 | High | 16 | 2 | Premium | discount 15% | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | yes |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk | free add-on | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | yes |
| TP02113 | 0.7454 | High | 50 | 3 | Loyal Mainstream | setup call | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | yes |

| figure | got | reference | match |
|---|---|---|---|
| rows where the action matches the rule | 15 | 15 | yes |

Rule (retention_offers_policy.txt): High with 3 or more failed recharges -> auto-renew setup call and 7 day grace extension; otherwise High with tenure of 12 months or more -> loyalty discount of 15 percent; otherwise High -> free add-on pack for 2 months; Medium and Low -> no retention offer.
