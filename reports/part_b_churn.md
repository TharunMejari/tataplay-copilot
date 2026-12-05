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

## Task 5 - Tuning with cross-validation (training rows only)

| model | combinations | fits (x5 folds) | best parameters | best mean CV F1 | CV F1 std |
|---|---|---|---|---|---|
| logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 |
| random forest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

### Logistic regression: every C

| C | mean CV F1 | std |
|---|---|---|
| 0.01 | 0.415 | 0.032 |
| 0.1 | 0.5 | 0.041 |
| 1 | 0.503 | 0.029 |
| 10 | 0.505 | 0.032 |
| 100 | 0.507 | 0.035 |

### Checks

| figure | got | reference | match |
|---|---|---|---|
| LR combinations | 5 | 5 | yes |
| LR best C | 100 | 100 | yes |
| LR best mean CV F1 | 0.507 | 0.507 (±0.03) | yes |
| LR CV F1 std | 0.035 | 0.035 (±0.03) | yes |
| LR: every C >= 0.1 within 0.01 of best | True | True | yes |
| RF combinations | 45 | 45 | yes |
| RF fits | 225 | 225 | yes |
| RF best max_depth | 8 | 8 | yes |
| RF best max_features | 5 | 5 | yes |
| RF best n_estimators | 100 | 100 | yes |
| RF best mean CV F1 | 0.439 | 0.434 (±0.03) | yes |
| RF CV F1 std | 0.061 | 0.06 (±0.03) | yes |

The **logistic regression** is the more consistent model across folds (CV F1 std 0.035 versus 0.061 for the random forest). This matters because each fold is a different sample of subscribers, so a small spread means the score we expect on next month's subscribers is predictable; a large spread means a single lucky or unlucky split could have made the model look better or worse than it really is, and a hyper-parameter choice made on such noisy scores is less trustworthy. Note that the F1 here uses the default 0.5 cut-off; task 6 replaces it with a cost-based threshold.

## Task 6 - Cost-based alert threshold (validation), then a single test evaluation

Cost = 1,200 x missed churners + 300 x needless offers, on the 480 validation subscribers; a subscriber is flagged when churn probability >= threshold.

| threshold | logistic regression val cost (INR) | random forest val cost (INR) |
|---|---|---|
| 0.1 | 65400 | 76800 |
| 0.15 | 61200 | 63600 |
| 0.2 | 56400 | 55800 |
| 0.25 | 60600 | 54300 |
| 0.3 | 61500 | 53100 |
| 0.35 | 62400 | 58800 |
| 0.4 | 63900 | 58200 |
| 0.45 | 66600 | 66000 |
| 0.5 | 72300 | 75600 |
| 0.55 | 75300 | 89700 |
| 0.6 | 79500 | 100500 |
| 0.65 | 80400 | 107100 |
| 0.7 | 85800 | 109200 |
| 0.75 | 88500 | 118800 |
| 0.8 | 91800 | 122400 |
| 0.85 | 98400 | 122400 |
| 0.9 | 109200 | 123600 |

| figure | got | reference | match |
|---|---|---|---|
| random forest cheapest val threshold | 0.3 | 0.3 (±0.1) | yes |
| random forest val cost at that threshold (INR) | 53100 | 51900 (±5000) | yes |
| logistic regression cheapest val threshold | 0.2 | 0.2 (±0.1) | yes |
| logistic regression val cost at that threshold (INR) | 56400 | 56400 (±5000) | yes |

### Test set (touched once, thresholds fixed from validation)

| policy | TN | FP | FN | TP | precision | recall | F1 | cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|
| random forest @ 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44% |
| logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |
| no action (flag nobody) | 377 | 0 | 103 | 0 | - | 0 | 0 | 123,600 | 100% |
| offer everybody | 0 | 377 | 0 | 103 | 0.215 | 1 | 0.353 | 113,100 | 92% |

| figure | got | reference | match |
|---|---|---|---|
| test churners | 103 | 103 | yes |
| no-action cost (INR) | 123600 | 123600 | yes |
| offer-everybody cost (INR) | 113100 | 113100 | yes |
| random forest test TN (+-15%) | 310 | 311 (±46.6) | yes |
| random forest test FP (+-15%) | 67 | 66 (±9.9) | yes |
| random forest test FN (+-15%) | 29 | 29 (±4.3) | yes |
| random forest test TP (+-15%) | 74 | 74 (±11.1) | yes |
| random forest test precision | 0.525 | 0.529 (±0.03) | yes |
| random forest test recall | 0.718 | 0.718 (±0.03) | yes |
| random forest test f1 | 0.607 | 0.609 (±0.03) | yes |
| random forest test cost (INR) | 54900 | 54600 (±5000) | yes |
| logistic regression test TN (+-15%) | 275 | 275 (±41.2) | yes |
| logistic regression test FP (+-15%) | 102 | 102 (±15.3) | yes |
| logistic regression test FN (+-15%) | 17 | 17 (±2.5) | yes |
| logistic regression test TP (+-15%) | 86 | 86 (±12.9) | yes |
| logistic regression test precision | 0.457 | 0.457 (±0.03) | yes |
| logistic regression test recall | 0.835 | 0.835 (±0.03) | yes |
| logistic regression test f1 | 0.591 | 0.591 (±0.03) | yes |
| logistic regression test cost (INR) | 51000 | 51000 (±5000) | yes |

### Model selection (by validation cost)

Selected: **random forest** with threshold **0.30** (validation cost INR 53,100 versus INR 56,400 for the logistic regression at 0.20).

The random forest is chosen because it had the lower cost on the validation set, which is the only data we allowed ourselves to compare models on; the test result was not used for this choice. Its price is explainability: the retention desk cannot read a single formula from 100 trees, so we explain it with feature importances (task 7) and back that up with the logistic-regression signs, which point the same way (more support calls and failed recharges raise risk, longer tenure lowers it). The logistic regression would be easier to defend line by line, but on validation it cost more and the two curves are close, so we take the cheaper model and keep the linear model as the plain-language explanation for agents.

On the test set the logistic regression happens to be cheaper (INR 51,000 versus INR 54,900). We do not switch: choosing a model because of its test result would turn the test set into a second validation set, and its estimate would no longer be unbiased. Both models are well under the 60%-of-no-action bar.

| figure | got | reference | match |
|---|---|---|---|
| selected test cost <= 60% of no-action (INR) | True | True | yes |
| selected test recall >= 0.55 | True | True | yes |
| selected test F1 >= 0.50 | True | True | yes |

## Task 7 - Explain, persist and score

### (a) Random forest: top 5 feature importances

| feature (get_feature_names_out) | importance | business reading |
|---|---|---|
| num__support_calls_90d | 0.196 | Repeated calls to support are the clearest sign of a frustrated subscriber about to leave. |
| num__recency_days | 0.091 | The longer since the last successful recharge, the more the subscriber has already drifted away. |
| num__tenure_months | 0.082 | New subscribers have not built a habit yet; long-tenured ones rarely leave. |
| num__n_success_6m | 0.079 | More successful recharges mean a steadier paying relationship. |
| num__hd_hours_per_week | 0.067 | HD viewing tracks overall engagement, so more of it means lower risk. |

| figure | got | reference | match |
|---|---|---|---|
| RF top feature | num__support_calls_90d | num__support_calls_90d | yes |
| RF importance support_calls_90d | 0.196 | 0.2 (±0.03) | yes |
| RF importance recency_days | 0.091 | 0.09 (±0.03) | yes |
| RF importance tenure_months | 0.082 | 0.08 (±0.03) | yes |

### (a) Logistic regression: coefficient signs (standardised numerics)

| feature | coefficient | sign | business reading |
|---|---|---|---|
| num__support_calls_90d | 1.075 | + (raises risk) | Repeated calls to support are the clearest sign of a frustrated subscriber about to leave. |
| num__tenure_months | -0.511 | - (lowers risk) | New subscribers have not built a habit yet; long-tenured ones rarely leave. |
| num__n_failed_6m | 0.211 | + (raises risk) | Failed recharges interrupt service and push subscribers to cancel. |
| num__recency_days | 0.273 | + (raises risk) | The longer since the last successful recharge, the more the subscriber has already drifted away. |
| num__hours_watched_per_week | -0.043 | - (lowers risk) | Heavy viewers get more value from the service and stay. |
| cat__auto_renew_No | 0.289 | + (raises risk) | Without auto-renew every cycle is a fresh decision to leave. |

| figure | got | reference | match |
|---|---|---|---|
| LR coef support_calls_90d | 1.07 | 1.07 (±0.1) | yes |
| LR coef tenure_months | -0.51 | -0.51 (±0.1) | yes |
| LR coef n_failed_6m | 0.21 | 0.21 (±0.1) | yes |
| LR signs (+, -, +) | (True, True, True) | (True, True, True) | yes |

### (b) Saved model

| item | value |
|---|---|
| file | outputs/churn_model.joblib |
| selected model | random forest |
| alert threshold (chosen on validation) | 0.30 |
| flag rule | churn_probability >= 0.30 |

| figure | got | reference | match |
|---|---|---|---|
| reloaded model reproduces test probabilities and flags exactly | True | True | yes |

### (c) Test scores

Wrote `outputs/test_scores.csv` (probabilities from the selected random forest).

| figure | got | reference | match |
|---|---|---|---|
| test_scores.csv rows | 480 | 480 | yes |
| test_scores.csv columns | subscriber_id,churn_probability,churned | subscriber_id,churn_probability,churned | yes |

### (d) No test leakage

No imputer, scaler, encoder or threshold search saw test rows. Every model is a single Pipeline (imputers, scaler and one-hot encoder, then the classifier), so preprocessing is re-learned inside each cross-validation fold and on the training rows only; the alert threshold was chosen on the validation set; the test set was scored once, at the end, with everything already fixed. The order of use was:

1. **Train (1,440 rows)**: fit every pipeline; 5-fold stratified cross-validation and GridSearchCV for hyper-parameters; refit the best pipelines on all training rows.
2. **Validation (480 rows)**: leakage experiment, baselines and the tree-depth sweep; predict_proba of the tuned models, the cost curve over thresholds 0.10-0.90, the cheapest threshold per model and the choice of the final model by validation cost.
3. **Test (480 rows)**: one evaluation of each tuned model at its validation threshold (confusion counts, precision, recall, F1, cost), the joblib reload check and `outputs/test_scores.csv`.
