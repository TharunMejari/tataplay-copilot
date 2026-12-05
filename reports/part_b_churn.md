# Part B - Churn prediction you can trust

## Task 1 - Framing the problem

| question | answer |
|---|---|
| What decision does the prediction drive? | Whether to make a subscriber a retention offer before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk calls flagged subscribers with a retention offer; unflagged subscribers get no outreach. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Number, category or absent? | A category (binary classification). |
| What does a wrong prediction cost? | Missed churner (false negative): INR 1,200 lost revenue. Needless offer (false positive): INR 300. A miss costs 4x a needless offer. |

| figure | got | reference | match |
|---|---|---|---|
| subscribers | 2400 | 2400 | yes |
| churners | 514 | 514 | yes |
| churn rate % | 21.42 | 21.42 | yes |

## Task 2a - Modelling table

Numeric features (12): tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days.

Categorical features (4): city, plan_id, payment_mode, auto_renew.

Recharge features are computed from the clean recharges as of 2026-03-31; subscribers with no recharge rows get 0 for both counts and a missing recency_days (imputed later inside the pipeline).

| figure | got | reference | match |
|---|---|---|---|
| numeric features | 12 | 12 | yes |
| categorical features | 4 | 4 | yes |
| recency_days missing | 76 | 76 | yes |

## Task 2b - Train / validation / test split

| set | rows | churners | churn rate |
|---|---|---|---|
| train | 1440 | 308 | 0.2139 |
| validation | 480 | 103 | 0.2146 |
| test | 480 | 103 | 0.2146 |

| figure | got | reference | match |
|---|---|---|---|
| train rows | 1440 | 1440 | yes |
| train churners | 308 | 308 | yes |
| validation rows | 480 | 480 | yes |
| validation churners | 103 | 103 | yes |
| test rows | 480 | 480 | yes |
| test churners | 103 | 103 | yes |

- **Train** (1,440 rows) is the only data that models, imputers, scalers and encoders are fitted on.
- **Validation** (480 rows) is used to compare models, pick hyper-parameters and choose the alert threshold, without touching the test set.
- **Test** (480 rows) is touched exactly once, at the very end, to give an unbiased estimate of the chosen model with its chosen threshold.

## Task 2c - Leakage experiment

From the data dictionary's *Known when* column, two columns only exist after the prediction date and must never be features: `closure_request_logged` (logged when the subscriber asks to close) and `next_cycle_recharge_inr` (the April recharge itself, blank for leavers). In the leaky run, closure_request_logged is a categorical column and next_cycle_recharge_inr a numeric one whose blanks stay missing and go through the same median imputer.

| random forest | val accuracy | val churn F1 |
|---|---|---|
| with leaky columns | 0.983 | 0.961 |
| without leaky columns | 0.823 | 0.514 |

| figure | got | reference | match |
|---|---|---|---|
| leaky val accuracy | 0.983 | 0.983 (±0.03) | yes |
| leaky val churn F1 | 0.961 | 0.961 (±0.03) | yes |
| clean val accuracy | 0.823 | 0.82 (±0.03) | yes |
| clean val churn F1 | 0.514 | 0.51 (±0.03) | yes |

The leaky model scores almost perfectly only because it reads the answer: a closure request and a blank next-cycle recharge are recorded after (or because) the subscriber decided to leave. On 2026-03-31, when the retention desk must act, neither column exists yet, so the model would have nothing to read and its real accuracy would collapse to that of the clean model or worse.

## Task 3 - Preprocessing without leakage

| figure | got | reference | match |
|---|---|---|---|
| output columns | 31 | 31 | yes |
| learned median age (train) | 38 | 38 (±0.03) | yes |
| scaler mean tenure_months (train) | 22.65 | 22.65 (±0.03) | yes |
| full-data mean tenure_months | 22.46 | 22.46 (±0.03) | yes |
| missing values after transform | 0 | 0 | yes |

The scaler's mean differs from the full-data mean because it was learned from the 1,440 training rows only; validation and test rows never influence it, which is exactly what keeps the preprocessing free of leakage.

## Task 4 - Baseline, simple models and overfitting (validation set)

| model | accuracy | precision | recall | F1 |
|---|---|---|---|---|
| majority baseline (always stays) | 0.785 | 0 | 0 | 0 |
| logistic regression | 0.833 | 0.646 | 0.495 | 0.56 |

| figure | got | reference | match |
|---|---|---|---|
| baseline val accuracy | 0.785 | 0.785 (±0.03) | yes |
| baseline val churn F1 | 0 | 0 (±0.03) | yes |
| logistic regression val accuracy | 0.833 | 0.833 (±0.03) | yes |
| logistic regression val precision | 0.646 | 0.646 (±0.03) | yes |
| logistic regression val recall | 0.495 | 0.495 (±0.03) | yes |
| logistic regression val f1 | 0.56 | 0.56 (±0.03) | yes |

### Unrestricted tree and forest

| model | train accuracy | val churn F1 |
|---|---|---|
| decision tree | 1 | 0.459 |
| random forest | 1 | 0.514 |

| figure | got | reference | match |
|---|---|---|---|
| decision tree train accuracy | 1 | 1 (±0.03) | yes |
| decision tree val churn F1 | 0.459 | 0.46 (±0.03) | yes |
| random forest train accuracy | 1 | 1 (±0.03) | yes |
| random forest val churn F1 | 0.514 | 0.51 (±0.03) | yes |

### Decision tree max_depth sweep

| max_depth | train accuracy | val churn F1 | gap (train acc - val F1) |
|---|---|---|---|
| 1 | 0.815 | 0.434 | 0.381 |
| 2 | 0.832 | 0.413 | 0.419 |
| 3 | 0.839 | 0.408 | 0.431 |
| 4 | 0.844 | 0.422 | 0.422 |
| 5 | 0.863 | 0.529 | 0.334 |
| 6 | 0.883 | 0.545 | 0.338 |
| 7 | 0.908 | 0.488 | 0.42 |
| 8 | 0.924 | 0.489 | 0.435 |
| 9 | 0.944 | 0.468 | 0.476 |
| 10 | 0.957 | 0.44 | 0.517 |

| figure | got | reference | match |
|---|---|---|---|
| train accuracy at depth 1 | 0.815 | 0.815 (±0.03) | yes |
| train accuracy at depth 10 | 0.957 | 0.957 (±0.03) | yes |
| best val F1 | 0.545 | 0.545 (±0.03) | yes |
| best depth within 5-7 | True | True | yes |
| val F1 at depth 10 | 0.44 | 0.44 (±0.03) | yes |

Best validation F1 is at depth 6. As depth grows, training accuracy keeps climbing while validation F1 peaks and then falls, so the widening gap shows the tree is memorising noise in the 1,440 training rows rather than learning patterns that carry over to new subscribers. A greedy tree overfits because each split is chosen only to purify the current node, with no look-ahead or penalty, so left unchecked it keeps splitting until tiny leaves fit individual training rows.
