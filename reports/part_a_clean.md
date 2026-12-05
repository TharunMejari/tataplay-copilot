# Part A - Audit and cleaning

## Task 2 - Audit of the raw tables

### subscribers.csv: shape 2415 rows x 17 columns

| column | dtype | missing | missing_% |
|---|---|---|---|
| subscriber_id | str | 0 | 0 |
| city | str | 0 | 0 |
| plan_id | str | 0 | 0 |
| tenure_months | int64 | 0 | 0 |
| age | float64 | 99 | 4.1 |
| payment_mode | str | 116 | 4.8 |
| auto_renew | str | 0 | 0 |
| add_on_count | int64 | 0 | 0 |
| monthly_recharge_inr | int64 | 0 | 0 |
| hours_watched_per_week | float64 | 0 | 0 |
| hd_hours_per_week | float64 | 0 | 0 |
| sports_hours_per_week | float64 | 0 | 0 |
| channels_watched | int64 | 0 | 0 |
| support_calls_90d | int64 | 0 | 0 |
| closure_request_logged | str | 0 | 0 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0 |

### recharges.csv: shape 13055 rows x 6 columns

| column | dtype | missing | missing_% |
|---|---|---|---|
| recharge_id | str | 0 | 0 |
| subscriber_id | str | 0 | 0 |
| recharge_date | str | 0 | 0 |
| amount_inr | str | 0 | 0 |
| status | str | 0 | 0 |
| channel | str | 0 | 0 |

### Audit figures - subscribers.csv

| figure | got | reference | match |
|---|---|---|---|
| subscribers rows | 2415 | 2415 | yes |
| subscribers exact duplicate rows | 15 | 15 | yes |
| distinct subscriber_id | 2400 | 2400 | yes |
| blank age | 99 | 99 | yes |
| age values outside 10-100 | 6 | 6 | yes |
| blank payment_mode | 116 | 116 | yes |
| distinct raw city spellings | 22 | 22 | yes |
| distinct raw auto_renew spellings | 6 | 6 | yes |
| blank next_cycle_recharge_inr | 516 | 516 | yes |

### Audit figures - recharges.csv

| figure | got | reference | match |
|---|---|---|---|
| recharges rows | 13055 | 13055 | yes |
| recharges exact duplicate rows | 60 | 60 | yes |
| distinct recharge_id | 12995 | 12995 | yes |
| amount_inr values that are not plain numbers | 366 | 366 | yes |
| distinct raw status spellings | 6 | 6 | yes |
| rows whose subscriber_id is not in subscribers.csv | 10 | 10 | yes |

Raw spellings found - city: 'BENGALURU ', 'Bangalore', 'Bengaluru', 'Bombay', 'Calcutta', 'Chennai', 'Delhi', 'Hyd', 'Hyderabad', 'Kolkata', 'Madras', 'Mumbai', 'New Delhi', 'PUNE', 'Pune', 'bengaluru', 'chennai', 'delhi', 'hyderabad', 'kolkata', 'mumbai', 'pune'; auto_renew: N, No, Y, Yes, no, yes; status: FAILED, SUCCESS, Success, failed, pending, success. Non-numeric amounts all have the form `INR <number>`.

## Task 3 - Clean subscribers

| figure | got | reference | match |
|---|---|---|---|
| rows after removing duplicates | 2400 | 2400 | yes |
| city Mumbai | 524 | 524 | yes |
| city Delhi | 436 | 436 | yes |
| city Chennai | 391 | 391 | yes |
| city Bengaluru | 386 | 386 | yes |
| city Hyderabad | 262 | 262 | yes |
| city Pune | 245 | 245 | yes |
| city Kolkata | 156 | 156 | yes |
| auto_renew No | 1355 | 1355 | yes |
| auto_renew Yes | 1045 | 1045 | yes |
| missing age | 104 | 104 | yes |
| missing payment_mode | 114 | 114 | yes |
| churned subscribers | 514 | 514 | yes |
| churn rate % | 21.42 | 21.42 | yes |

## Task 4 - Clean recharges

| figure | got | reference | match |
|---|---|---|---|
| rows after duplicates and orphans removed | 12985 | 12985 | yes |
| amounts rebuilt | 364 | 364 | yes |
| status success | 11442 | 11442 | yes |
| status failed | 1422 | 1422 | yes |
| status pending | 121 | 121 | yes |
| total successful amount INR | 6457573 | 6457573 | yes |

## Cleaning log

| table | rule | measure | count |
|---|---|---|---|
| subscribers | drop exact duplicate rows | rows removed | 15 |
| subscribers | city: trim, ignore case, map aliases (Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd), title-case | values changed | 892 |
| subscribers | auto_renew: map Y / yes / N / no to Yes / No | values changed | 695 |
| subscribers | age outside 10-100 set to missing | values changed | 6 |
| recharges | drop exact duplicate rows | rows removed | 60 |
| recharges | drop rows whose subscriber_id is not a known subscriber | rows removed | 10 |
| recharges | status lower-cased | values changed | 5099 |
| recharges | amount_inr converted to a number; text values (e.g. 'INR 498') rebuilt as the subscriber's monthly_recharge_inr | values rebuilt | 364 |
| recharges | recharge_date parsed as a date (format YYYY-MM-DD) | values that failed to parse | 0 |
| plans | copied unchanged | values changed | 0 |
| all tables | missing values filled | values filled | 0 |

No missing value was imputed in Part A: the 104 missing ages, 114 missing payment modes and the blank next_cycle_recharge_inr values stay missing, because imputation belongs inside the Part B pipeline after the train/validation/test split, so that no test row can influence the filled values.

Clean outputs: data/clean/subscribers.csv (2400 rows), data/clean/recharges.csv (12985 rows), data/clean/plans.csv (copied unchanged).
