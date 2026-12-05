# Part C - Spend model and revenue at risk

## Task 3 - Collinearity and a spend model

### (a) Correlation of the viewing columns

| index | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1 |

Pairs with |r| > 0.9:

| feature 1 | feature 2 | r |
|---|---|---|
| hours_watched_per_week | hd_hours_per_week | 0.979 |
| hours_watched_per_week | sports_hours_per_week | 0.947 |
| hours_watched_per_week | channels_watched | 0.938 |
| hd_hours_per_week | sports_hours_per_week | 0.927 |
| hd_hours_per_week | channels_watched | 0.921 |

| figure | got | reference | match |
|---|---|---|---|
| r(hours_watched_per_week, hd_hours_per_week) | 0.979 | 0.979 (±0.01) | yes |
| r(hours_watched_per_week, sports_hours_per_week) | 0.947 | 0.947 (±0.01) | yes |
| r(hours_watched_per_week, channels_watched) | 0.938 | 0.938 (±0.01) | yes |
| r(hd_hours_per_week, sports_hours_per_week) | 0.927 | 0.927 (±0.01) | yes |
| r(hd_hours_per_week, channels_watched) | 0.921 | 0.921 (±0.01) | yes |
| pairs above 0.9 | 5 | 5 | yes |
| r(sports, channels) (below the line) | 0.891 | 0.891 (±0.01) | yes |

### (b) Next-cycle spend model (stayers only)

| figure | got | reference | match |
|---|---|---|---|
| train rows | 1508 | 1508 | yes |
| test rows | 378 | 378 | yes |

| model | best alpha | CV R2 (train, 5-fold) | test R2 | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | - | 0.9941 | 0.993 | 20.16 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Alpha was chosen with GridSearchCV(cv=5, scoring='r2') on the 1,508 training rows only; the 378 test rows were used once, for the figures above.

| figure | got | reference | match |
|---|---|---|---|
| LinearRegression test R2 | 0.993 | 0.993 (±0.03) | yes |
| LinearRegression test MAE | 20.16 | 20 (±3) | yes |
| LinearRegression test RMSE | 24.7 | 25 (±3) | yes |
| Ridge test R2 | 0.993 | 0.993 (±0.03) | yes |
| Ridge test MAE | 20.16 | 20 (±3) | yes |
| Ridge test RMSE | 24.7 | 25 (±3) | yes |
| Lasso test R2 | 0.993 | 0.993 (±0.03) | yes |
| Lasso test MAE | 20.11 | 20 (±3) | yes |
| Lasso test RMSE | 24.65 | 25 (±3) | yes |
| Ridge best alpha | 0.01 | 0.01 | yes |
| Lasso best alpha | 0.1 | 0.1 | yes |

### (c) Lasso removes features

| feature | Lasso coefficient (standardised) |
|---|---|
| monthly_recharge_inr | 269.6 |
| tenure_months | 0 |
| hours_watched_per_week | -0 |
| hd_hours_per_week | 30.9803 |
| sports_hours_per_week | 23.8672 |
| channels_watched | 0 |
| support_calls_90d | -0.9309 |

| figure | got | reference | match |
|---|---|---|---|
| Lasso coefficients exactly zero | tenure_months, hours_watched_per_week, channels_watched | tenure_months, hours_watched_per_week, channels_watched | yes |

Correlations on the training rows: hours_watched_per_week moves with hd_hours_per_week (r = 0.98) and sports_hours_per_week (0.95), and channels_watched with hd_hours_per_week (0.92), so once HD and sports hours are in the model, total hours and channels repeat what is already there. Monthly recharge alone tracks next-cycle spend at r = 0.99, and tenure_months' weaker link with spend (r = 0.30) is shared with monthly recharge (r = 0.27) and viewing (r = 0.39), so it adds nothing of its own. The L1 penalty charges for every unit of coefficient whichever correlated feature carries it, so Lasso keeps one member of each redundant group and sets the others exactly to zero, because dropping a feature whose information is already present costs almost no fit but saves penalty.

### (d) Coefficient stability

| subsample (random_state) | LinearRegression coef | Ridge(30) coef |
|---|---|---|
| 0 | -5.731 | 13.26 |
| 1 | -1.712 | 15.554 |
| 2 | -4.839 | 13.581 |
| 3 | -7.736 | 13.024 |
| 4 | -4.733 | 13.786 |

| statistic | LinearRegression | Ridge(alpha=30) |
|---|---|---|
| std, ddof=0 (population) | 1.945 | 0.896 |
| std, ddof=1 (sample) | 2.175 | 1.001 |

| figure | got | reference | match |
|---|---|---|---|
| std ddof=0 LinearRegression | 1.945 | 1.95 (±0.2) | yes |
| std ddof=0 Ridge(30) | 0.896 | 0.9 (±0.2) | yes |
| std ddof=1 LinearRegression | 2.175 | 2.17 (±0.2) | yes |
| std ddof=1 Ridge(30) | 1.001 | 1 (±0.2) | yes |
| Ridge std < LinearRegression std | True | True | yes |

The reported figure is the population standard deviation (np.std, ddof=0); ddof=1 is shown alongside. With four viewing columns correlated above 0.9, plain least squares can trade weight between them almost for free, so the hours_watched_per_week coefficient swings with whichever 80% of rows it sees, even though the predictions barely change. Ridge's penalty shares the weight across the correlated group and shrinks it, so the coefficient is about half as variable; individual coefficients of correlated features should therefore not be read as the effect of that one feature, only the group's combined contribution and the predictions are trustworthy.

## Task 4 - Revenue at risk

| figure | got | reference | match |
|---|---|---|---|
| test_scores.csv rows | 480 | 480 | yes |

Next-cycle recharge was predicted for every test subscriber (including those who left) with the tuned Ridge pipeline (alpha = 0.01); revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr. The top 15, written to `outputs/retention_priority.csv`:

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | 973.55 | 795.99 | Premium | 1 |
| TP02346 | 0.727 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.5828 | 1194.1 | 695.89 | Premium | 1 |
| TP00923 | 0.5319 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.7046 | 908.66 | 640.2 | At-Risk | 1 |
| TP00453 | 0.5758 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Loyal Mainstream | 1 |
| TP02317 | 0.4429 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.3662 | 1320.75 | 483.72 | Premium | 0 |
| TP01015 | 0.4021 | 1195.13 | 480.61 | Premium | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.4435 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.7454 | 621.59 | 463.34 | Loyal Mainstream | 1 |

| figure | got | reference | match |
|---|---|---|---|
| top-15 who actually churned | 12 | 12 | yes |
| retention_priority.csv rows | 15 | 15 | yes |

These 15 subscribers hold INR 8,716.53 of expected revenue at risk, and 12 of them actually churned (base rate 21%). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
