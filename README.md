# Tata Play Subscriber Retention & Support Copilot

## Overview

The Copilot is one internal tool for the retention and support desks, built in four connected Parts. Part A audits and cleans the raw subscriber and recharge exports and stores them in a SQLite database with four analytical SQL queries. Part B predicts which subscribers will cancel in April 2026 with a leakage-free scikit-learn pipeline, tuned with cross-validation and given an alert threshold chosen by the cost of mistakes. Part C groups subscribers into four K-means segments, predicts each subscriber's next-cycle recharge with regularised linear models, and combines this with Part B into a ranked list of revenue at risk. Part D adds the language-model side through a retrying chat-API client: a few-shot ticket classifier, a Pydantic-validated ticket-extraction pipeline, a retrieval-augmented policy assistant over five policy documents, and a retention-brief writer that joins the database, churn model, segments and policy retrieval into one validated recommendation per subscriber. Every language-model call goes to the supplied offline mock, so the whole project runs without a key, an account or a paid service.

### Repository layout

| file | purpose | Part |
|---|---|---|
| generate_data.py | supplied generator: writes data/raw/*.csv and data/policies/*.txt (unmodified) | setup |
| mock_llm.py | supplied offline chat-completion mock (unmodified) | D |
| requirements.txt | exact pinned environment (full pip freeze) | setup |
| .gitignore | excludes .venv, .env, caches and images | setup |
| part_a_clean.py | audit of the raw tables, cleaning rules, data/clean/*.csv | A |
| part_a_sql.py | builds data/tataplay.db and runs the four queries | A |
| sql/queries.sql | the four SQL queries (Q1-Q4) | A |
| features.py | shared feature builder and leakage-safe preprocessor (used by Part B and copilot.py) | B, D |
| part_b_churn.py | framing, split, leakage experiment, tuning, cost threshold, test evaluation, saved model | B |
| part_c_segments.py | K-means sweep, segment profiles, outputs/segments.csv | C |
| part_c_spend.py | collinearity, spend models, coefficient stability, outputs/retention_priority.csv | C |
| llm_client.py | call_llm(): headers, status checks, truncation flag, retry on 429, LLM_MODE=live switch | D |
| part_d_client_demo.py | the four client demonstrations (401/404, truncation, no memory, rate limits) | D |
| part_d_classify.py | weak / zero-shot / few-shot ticket classification | D |
| part_d_extract.py | LangChain extraction chain with Pydantic validation and retry | D |
| rag.py | chunking, Chroma collection, retrieval, grounded answers (imported by copilot.py) | D |
| part_d_rag.py | retrieval evaluation, threshold, grounded vs ungrounded, chunk-size comparison | D |
| copilot.py | build_brief(): retention brief for each of the 15 priority subscribers | D |
| report_utils.py | prints every reported figure as got / ref and writes reports/*.md | all |
| reports/*.md | per-script result tables (the source of every number below) | all |
| data/raw/, data/policies/ | generated raw exports, tickets, evaluation questions and policies | setup |
| data/clean/, data/tataplay.db | cleaned tables and SQLite database | A |
| outputs/ | churn_model.joblib, test_scores.csv, segments.csv, retention_priority.csv, ticket_classification.csv, ticket_extractions.jsonl, rag_eval.csv, retention_briefs.jsonl | B, C, D |

### Environment actually used

Python 3.11.9 on Windows 11, SQLite 3.45.1 (window functions need 3.25 or newer). requirements.txt is the complete output of pip freeze from this environment (it was checked to be identical). The versions that determine the results:

| library | installed version |
|---|---|
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| joblib | 1.6.0 |
| pydantic | 2.14.4 |
| langchain-core | 1.8.4 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.3.0 |
| torch | 2.15.0 |
| transformers | 5.26.0 |
| requests | 2.34.2 |

These match the brief's reference versions for every library it names.

Embedding function: Chroma's SentenceTransformerEmbeddingFunction with all-MiniLM-L6-v2 (sentence-transformers on PyTorch). The ONNXMiniLM_L6_V2 fallback in rag.py was not used.

## Reproduce

Run every command from the repository root.

1. Create a virtual environment with Python 3.11 (the pinned pandas 3.1.1 does not install on older versions):

   ```
   python -m venv .venv
   ```

   If `python --version` does not report 3.11, create the environment with the 3.11 interpreter instead: `py -3.11 -m venv .venv` on Windows, or `python3.11 -m venv .venv` on macOS / Linux.

2. Activate it.
   Windows (PowerShell or cmd):

   ```
   .venv\Scripts\activate
   ```

   macOS / Linux:

   ```
   source .venv/bin/activate
   ```

   After activation, `python --version` should print Python 3.11.x.

3. Install the pinned libraries (this includes PyTorch, a large download):

   ```
   pip install -r requirements.txt
   ```

4. Generate the raw data and policy files:

   ```
   python generate_data.py
   ```

5. Part A - audit and clean:

   ```
   python part_a_clean.py
   ```

6. Part A - SQLite database and queries:

   ```
   python part_a_sql.py
   ```

7. Part B - churn model:

   ```
   python part_b_churn.py
   ```

8. Part C - segments:

   ```
   python part_c_segments.py
   ```

9. Part C - spend model and revenue at risk:

   ```
   python part_c_spend.py
   ```

10. Part D task 1 - client demonstrations:

    ```
    python part_d_client_demo.py
    ```

11. Part D task 2 - ticket classification:

    ```
    python part_d_classify.py
    ```

12. Part D task 3 - validated extraction:

    ```
    python part_d_extract.py
    ```

13. Part D task 4 - retrieval evaluation:

    ```
    python part_d_rag.py
    ```

14. Part D task 5 - retention briefs:

    ```
    python copilot.py
    ```

One-time download: the first run of step 13 downloads the all-MiniLM-L6-v2 embedding model (about 90 MB, free, no key or account) and caches it; step 14 and later runs reuse the cache, so only that first run needs an internet connection. No script makes a language-model network call. Each script prints every reported figure as got / reference and writes its tables to reports/.

## Part A

### Task 2 - Audit of the raw tables

subscribers.csv has 2,415 rows x 17 columns; recharges.csv has 13,055 rows x 6 columns.

| figure (subscribers.csv) | mine | reference |
|---|---|---|
| rows | 2415 | 2415 |
| exact duplicate rows | 15 | 15 |
| distinct subscriber_id | 2400 | 2400 |
| blank age | 99 | 99 |
| age values outside 10-100 | 6 | 6 |
| blank payment_mode | 116 | 116 |
| distinct raw city spellings | 22 | 22 |
| distinct raw auto_renew spellings | 6 | 6 |
| blank next_cycle_recharge_inr | 516 | 516 |

| figure (recharges.csv) | mine | reference |
|---|---|---|
| rows | 13055 | 13055 |
| exact duplicate rows | 60 | 60 |
| distinct recharge_id | 12995 | 12995 |
| amount_inr values that are not plain numbers | 366 | 366 |
| distinct raw status spellings | 6 | 6 |
| rows whose subscriber_id is not in subscribers.csv | 10 | 10 |

Missing values per column: in subscribers.csv only age (99, 4.1%), payment_mode (116, 4.8%) and next_cycle_recharge_inr (516, 21.37%) have blanks; recharges.csv has none.

Raw spellings found:

- city: 'BENGALURU ', 'Bangalore', 'Bengaluru', 'Bombay', 'Calcutta', 'Chennai', 'Delhi', 'Hyd', 'Hyderabad', 'Kolkata', 'Madras', 'Mumbai', 'New Delhi', 'PUNE', 'Pune', 'bengaluru', 'chennai', 'delhi', 'hyderabad', 'kolkata', 'mumbai', 'pune'
- auto_renew: N, No, Y, Yes, no, yes
- status: FAILED, SUCCESS, Success, failed, pending, success
- every non-numeric amount has the form "INR <number>"

### Task 3 - Clean subscribers

| figure | mine | reference |
|---|---|---|
| rows after removing duplicates | 2400 | 2400 |
| Mumbai / Delhi / Chennai / Bengaluru | 524 / 436 / 391 / 386 | 524 / 436 / 391 / 386 |
| Hyderabad / Pune / Kolkata | 262 / 245 / 156 | 262 / 245 / 156 |
| auto_renew No / Yes | 1355 / 1045 | 1355 / 1045 |
| missing age (after out-of-range ages set to missing) | 104 | 104 |
| missing payment_mode | 114 | 114 |
| churned subscribers | 514 | 514 |
| churn rate | 21.42% | 21.42% |

### Task 4 - Clean recharges

| figure | mine | reference |
|---|---|---|
| rows after duplicates and orphans removed | 12985 | 12985 |
| amounts rebuilt | 364 | 364 |
| status success / failed / pending | 11442 / 1422 / 121 | 11442 / 1422 / 121 |
| total successful amount (INR) | 6,457,573 | 6,457,573 |

### Cleaning-rule log

| table | rule | measure | count |
|---|---|---|---|
| subscribers | drop exact duplicate rows | rows removed | 15 |
| subscribers | city: trim, ignore case, map aliases (Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd), title-case | values changed | 892 |
| subscribers | auto_renew: map Y / yes / N / no to Yes / No | values changed | 695 |
| subscribers | age outside 10-100 set to missing | values changed | 6 |
| recharges | drop exact duplicate rows | rows removed | 60 |
| recharges | drop rows whose subscriber_id is not a known subscriber | rows removed | 10 |
| recharges | status lower-cased | values changed | 5099 |
| recharges | amount_inr converted to a number; text values (for example 'INR 498') rebuilt as the subscriber's monthly_recharge_inr | values rebuilt | 364 |
| recharges | recharge_date parsed as a date (format YYYY-MM-DD) | values that failed to parse | 0 |
| plans | copied unchanged | values changed | 0 |
| all tables | missing values filled | values filled | 0 |

Outputs: data/clean/subscribers.csv (2,400 rows), data/clean/recharges.csv (12,985 rows), data/clean/plans.csv (copied unchanged).

### Why no imputation in Part A

No missing value was filled in Part A: the 104 missing ages, 114 missing payment modes and the blank next_cycle_recharge_inr values stay missing. Imputation belongs inside the Part B pipeline, after the train / validation / test split, so that the filled values are learned from training rows only and no test row can influence them; filling them here, on all 2,400 subscribers, would leak test information into the model.

### Task 5 - SQLite database and queries

data/tataplay.db holds subscribers (2,400 rows), recharges (12,985 rows) and plans (6 rows). The queries are in sql/queries.sql, and every query uses only recharges with status = 'success'.

**Q1 - Revenue by plan**

| plan_name | revenue_inr | avg_amount_inr | subscribers |
|---|---|---|---|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.6 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.3 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

All 18 values and the plan order match the reference exactly. Pandas cross-check (merge the clean CSVs, then groupby plan_name): Premium revenue 1,471,199, average 860.35 and 339 subscribers, identical to SQL.

**Q2 - Subscribers who never successfully recharged**

| figure | mine | reference |
|---|---|---|
| subscribers with no successful recharge | 76 | 76 |
| of whom tenure_months = 0 | 68 | 68 |

Their tenure: 0 months 68, 1 month 7, 2 months 1. An INNER JOIN keeps only subscribers with at least one matching successful recharge, so these 76 subscribers would simply disappear from the result with no error or warning; any count or average built on that join would describe only paying subscribers and silently drop the newest and most at-risk accounts, which is why a LEFT JOIN with an IS NULL filter is needed.

**Q3 - Ranking within a city**

| city | RANK() = 1 | DENSE_RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|---|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

Kolkata, first four rows (match the reference exactly):

| subscriber_id | total | rnk | dense_rnk | row_num |
|---|---|---|---|---|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

For "the top spender per city" RANK() is the right choice: it keeps every tied top spender and its numbers match real positions. ROW_NUMBER() arbitrarily drops tied subscribers (TP00917 spent the same INR 6,876 as TP00074 but gets row number 2 and is left out), and DENSE_RANK() returns the same rank-1 set but stops matching real positions after a tie (TP00143 shows as 2nd although two people spent more), so any top-N list built on it is wrong.

**Q4 - Running total for TP00010**

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

5 rows and a final running total of 2,490, both matching the reference.

## Part B

### Task 1 - Framing the problem

| question | answer |
|---|---|
| What decision does the prediction drive? | Whether to make a subscriber a retention offer before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk calls flagged subscribers with a retention offer; unflagged subscribers get no outreach. |
| Exact target column | churned (1 = cancelled in April 2026, 0 = stayed). |
| Number, category or absent? | A category (binary classification). |
| What does a wrong prediction cost? | Missed churner (false negative): INR 1,200 of lost revenue. Needless offer (false positive): INR 300. A miss costs 4x a needless offer. |

2,400 subscribers, 514 churners, churn rate 21.42% (all match the reference).

### Task 2 - Modelling table, split and leakage

Numeric features (12): tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days. Categorical features (4): city, plan_id, payment_mode, auto_renew. The three recharge features are computed from the clean recharges as of 2026-03-31; subscribers with no recharge rows get 0 for both counts and a missing recency_days (76 subscribers), which is imputed inside the pipeline.

| set | rows | churners | churn rate | role |
|---|---|---|---|---|
| train | 1440 | 308 | 0.2139 | the only data models, imputers, scalers and encoders are fitted on |
| validation | 480 | 103 | 0.2146 | compare models, pick hyper-parameters, choose the alert threshold |
| test | 480 | 103 | 0.2146 | touched once, at the end, for an unbiased estimate of the chosen model and threshold |

All six row and churner counts match the reference.

**Leakage experiment.** The data dictionary's Known-when column shows two columns that only exist after the prediction date: closure_request_logged (logged when the subscriber asks to close) and next_cycle_recharge_inr (the April recharge itself, blank for leavers). Both are excluded from every model except this one demonstration.

| random forest (validation) | accuracy | churn F1 | reference accuracy | reference F1 |
|---|---|---|---|---|
| with leaky columns | 0.983 | 0.961 | 0.983 | 0.961 |
| without leaky columns | 0.823 | 0.514 | 0.82 | 0.51 |

The leaky model scores almost perfectly only because it reads the answer: a closure request and a blank next-cycle recharge are recorded after, or because, the subscriber decided to leave. On 2026-03-31, when the retention desk must act, neither column exists yet, so its real accuracy would collapse to that of the clean model or worse.

### Task 3 - Preprocessing without leakage

| figure | mine | reference |
|---|---|---|
| output columns | 31 | 31 |
| learned median age (train) | 38 | 38 |
| scaler mean tenure_months (train) | 22.65 | 22.65 |
| full-data mean tenure_months | 22.46 | 22.46 |
| missing values after transform | 0 | 0 |

The scaler's mean differs from the full-data mean because it was learned from the 1,440 training rows only; validation and test rows never influence it, which is exactly what keeps the preprocessing free of leakage.

### Task 4 - Baseline, simple models and overfitting (validation set)

| model | accuracy | precision | recall | F1 |
|---|---|---|---|---|
| majority baseline (always stays) | 0.785 | 0 | 0 | 0 |
| logistic regression | 0.833 | 0.646 | 0.495 | 0.56 |

| unrestricted model | train accuracy | val churn F1 | reference val F1 |
|---|---|---|---|
| decision tree | 1 | 0.459 | 0.46 |
| random forest | 1 | 0.514 | 0.51 |

Decision tree max_depth sweep:

| max_depth | train accuracy | val churn F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.44 |

Best validation F1 is 0.545 at depth 6 (reference 0.545, inside the expected 5-7 range). As depth grows, training accuracy keeps climbing while validation F1 peaks and then falls, so the widening gap shows the tree memorising noise in the 1,440 training rows rather than learning patterns that carry over to new subscribers. A greedy tree overfits because each split is chosen only to purify the current node, with no look-ahead or penalty, so left unchecked it keeps splitting until tiny leaves fit individual training rows.

### Task 5 - Tuning with cross-validation (training rows only)

| model | combinations | fits (x5 folds) | best parameters | best mean CV F1 | CV F1 std | reference F1 / std |
|---|---|---|---|---|---|---|
| logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 | 0.507 / 0.035 |
| random forest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 | 0.434 / 0.06 |

| C | mean CV F1 | std |
|---|---|---|
| 0.01 | 0.415 | 0.032 |
| 0.1 | 0.5 | 0.041 |
| 1 | 0.503 | 0.029 |
| 10 | 0.505 | 0.032 |
| 100 | 0.507 | 0.035 |

Every C of 0.1 or more is within 0.01 of the best. The logistic regression is the more consistent model across folds (CV F1 std 0.035 versus 0.061). This matters because each fold is a different sample of subscribers: a small spread means the score expected on next month's subscribers is predictable, while a large spread means a single lucky or unlucky split could make a model look better or worse than it is, and a hyper-parameter choice made on such noisy scores is less trustworthy. These F1 values use the default 0.5 cut-off; task 6 replaces it with a cost-based threshold.

### Task 6 - Cost-based alert threshold, then one test evaluation

Cost = 1,200 x missed churners + 300 x needless offers on the 480 validation subscribers; a subscriber is flagged when churn probability >= threshold.

| threshold | logistic regression val cost (INR) | random forest val cost (INR) |
|---|---|---|
| 0.10 | 65400 | 76800 |
| 0.15 | 61200 | 63600 |
| 0.20 | 56400 | 55800 |
| 0.25 | 60600 | 54300 |
| 0.30 | 61500 | 53100 |
| 0.35 | 62400 | 58800 |
| 0.40 | 63900 | 58200 |
| 0.45 | 66600 | 66000 |
| 0.50 | 72300 | 75600 |
| 0.55 | 75300 | 89700 |
| 0.60 | 79500 | 100500 |
| 0.65 | 80400 | 107100 |
| 0.70 | 85800 | 109200 |
| 0.75 | 88500 | 118800 |
| 0.80 | 91800 | 122400 |
| 0.85 | 98400 | 122400 |
| 0.90 | 109200 | 123600 |

| cheapest validation threshold | mine | cost (INR) | reference threshold | reference cost (INR) |
|---|---|---|---|---|
| random forest | 0.30 | 53,100 | 0.30 | 51,900 |
| logistic regression | 0.20 | 56,400 | 0.20 | 56,400 |

Test set, touched once with the thresholds fixed from validation:

| policy | TN | FP | FN | TP | precision | recall | F1 | cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|
| random forest @ 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44% |
| logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |
| no action (flag nobody) | 377 | 0 | 103 | 0 | - | 0 | 0 | 123,600 | 100% |
| offer everybody | 0 | 377 | 0 | 103 | 0.215 | 1 | 0.353 | 113,100 | 92% |

References: random forest TN 311, FP 66, FN 29, TP 74, precision 0.529, recall 0.718, F1 0.609, cost INR 54,600; logistic regression TN 275, FP 102, FN 17, TP 86, precision 0.457, recall 0.835, F1 0.591, cost INR 51,000; no-action INR 123,600; offer-everybody INR 113,100. Every figure is within tolerance.

**Model selection.** The selected model is the **random forest at threshold 0.30**, chosen because its validation cost (INR 53,100) was lower than the logistic regression's (INR 56,400 at 0.20); validation is the only data the models were compared on. On the test set the logistic regression happens to be cheaper (INR 51,000 versus INR 54,900), but the choice was not switched: picking a model because of its test result would turn the test set into a second validation set, and its estimate would no longer be unbiased. The two validation curves are close, so the forest's price is explainability: the retention desk cannot read one formula from 100 trees, so it is explained with feature importances, backed by the logistic-regression signs, which point the same way. The selected model passes all three bars: test cost 44% of no-action (at most 60% required), recall 0.718 (at least 0.55) and F1 0.607 (at least 0.50).

### Task 7 - Explain, persist and score

Random forest, top 5 feature importances:

| feature (get_feature_names_out) | importance | reference | business reading |
|---|---|---|---|
| num__support_calls_90d | 0.196 | 0.20 | Repeated calls to support are the clearest sign of a frustrated subscriber about to leave. |
| num__recency_days | 0.091 | 0.09 | The longer since the last successful recharge, the more the subscriber has already drifted away. |
| num__tenure_months | 0.082 | 0.08 | New subscribers have not built a habit yet; long-tenured ones rarely leave. |
| num__n_success_6m | 0.079 | - | More successful recharges mean a steadier paying relationship. |
| num__hd_hours_per_week | 0.067 | - | HD viewing tracks overall engagement, so more of it means lower risk. |

Logistic regression coefficient signs (standardised numerics):

| feature | coefficient | reference | sign | business reading |
|---|---|---|---|---|
| num__support_calls_90d | 1.075 | 1.07 | + raises risk | Repeated calls to support signal a frustrated subscriber. |
| num__tenure_months | -0.511 | -0.51 | - lowers risk | Long-tenured subscribers rarely leave. |
| num__n_failed_6m | 0.211 | 0.21 | + raises risk | Failed recharges interrupt service and push subscribers to cancel. |
| num__recency_days | 0.273 | - | + raises risk | A long gap since the last recharge means the subscriber is drifting away. |
| num__hours_watched_per_week | -0.043 | - | - lowers risk | Heavy viewers get more value from the service and stay. |
| cat__auto_renew_No | 0.289 | - | + raises risk | Without auto-renew every cycle is a fresh decision to leave. |

Persisted model: outputs/churn_model.joblib (the random forest pipeline), alert threshold 0.30 chosen on validation, flag rule churn_probability >= 0.30. Reloading the file reproduces the test probabilities and flags exactly. outputs/test_scores.csv has 480 rows with columns subscriber_id, churn_probability, churned.

### No test leakage, and the order the sets were used

No imputer, scaler, encoder or threshold search saw test rows. Every model is a single Pipeline (imputers, scaler and one-hot encoder, then the classifier), so preprocessing is re-learned inside each cross-validation fold and on training rows only. The sets were used in this order:

1. **Train (1,440 rows):** fit every pipeline; 5-fold stratified cross-validation and GridSearchCV for hyper-parameters; refit the best pipelines on all training rows.
2. **Validation (480 rows):** leakage experiment, baselines and the tree-depth sweep; predict_proba of the tuned models, the cost curve over thresholds 0.10-0.90, the cheapest threshold per model and the choice of the final model by validation cost.
3. **Test (480 rows):** one evaluation of each tuned model at its validation threshold (confusion counts, precision, recall, F1, cost), the joblib reload check and outputs/test_scores.csv.

## Part C

### Task 1 - K-means

Features: tenure_months, hours_watched_per_week and monthly_recharge_inr of all 2,400 clean subscribers, standardised with StandardScaler; KMeans(n_clusters=K, n_init=10, random_state=42) for K = 2..8.

| K | inertia | silhouette | inertia drop vs K-1 | reference inertia / silhouette |
|---|---|---|---|---|
| 2 | 3728.2 | 0.42 | - | 3728.2 / 0.42 |
| 3 | 2813 | 0.346 | 915.2 | 2813 / 0.346 |
| 4 | 2193.9 | 0.34 | 619.1 | 2193.9 / 0.34 |
| 5 | 1781.1 | 0.343 | 412.8 | 1781.1 / 0.343 |
| 6 | 1502.5 | 0.344 | 278.6 | 1502.5 / 0.344 |
| 7 | 1292.8 | 0.364 | 209.7 | 1292.8 / 0.364 |
| 8 | 1191.4 | 0.336 | 101.4 | 1191.4 / 0.336 |

**Choice of K = 4.** Inertia falls by 915 from K=2 to 3 and 619 from 3 to 4, then by only 413, 279, 210 and 101, so the curve bends around K=4. Silhouette is almost flat across K=3..6 (0.34-0.35) and does not separate the candidates; K=4 sits at the elbow and gives four segments the retention desk can act on, including a clear Premium group and a clear early-tenure At-Risk group.

K=8 always has lower inertia than K=2 because inertia is the within-cluster sum of squared distances, and adding centroids can only shrink each point's distance to its nearest one, so inertia falls toward 0 as K grows. K=2 has the best silhouette because the data splits most cleanly into two broad groups (roughly high-spend heavy viewers versus the rest), and finer splits cut through dense regions and put neighbours in different clusters. Neither fact alone picks K, so K was chosen by the elbow, the silhouette and whether the segments make business sense together.

### Task 2 - Profile, name and assign

| segment_id | segment_name | size | mean tenure (months) | mean hours / week | mean monthly recharge (INR) | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Offer a cheaper plan or annual prepay saving instead of letting them lapse. |
| 1 | Loyal Mainstream | 543 | 34.2 | 22.2 | 560 | 13.4% | Tenure-based perks and a guided upgrade to HD or a sports add-on. |
| 2 | Premium | 480 | 34.2 | 33.6 | 942 | 10.6% | Priority service line, early access to new channels and add-on bundles. |
| 3 | At-Risk | 784 | 6.3 | 14.9 | 514 | 32.8% | Onboarding call, first-cycle discount and auto-renew nudge before the next recharge. |

| figure | mine | reference |
|---|---|---|
| segment sizes (sorted) | 480, 543, 593, 784 | 480, 543, 593, 784 |
| At-Risk size / mean tenure / churn rate | 784 / 6.32 / 0.328 | 784 / 6.3 / 0.33 |
| Premium size / mean monthly recharge / churn rate | 480 / 942.3 / 0.106 | 480 / 942 / 0.11 |

Segment ids are only labels and can be permuted by another seed, so names come from the profile: highest mean recharge is Premium, highest churn rate is At-Risk, the low-spend, low-viewing group is Budget Light Viewers and the long-tenure, mid-spend group is Loyal Mainstream. Churn only describes the segments; it was not a clustering input.

**New subscriber by hand** (tenure 4 months, 15 hours per week, INR 520; scaled [-1.206, -0.323, -0.143]):

| segment | distance |
|---|---|
| At-Risk | 0.153 |
| Budget Light Viewers | 1.708 |
| Loyal Mainstream | 2.094 |
| Premium | 3.117 |

The nearest centroid is At-Risk (reference At-Risk, distance 0.15; second-nearest 1.708 against a reference of 1.7), and kmeans.predict returns the same segment. outputs/segments.csv has 2,400 rows with columns subscriber_id, segment_id, segment_name.

### Task 3 - Collinearity and a spend model

**(a) Correlated viewing columns.** Five pairs have |r| > 0.9 (reference 5):

| feature 1 | feature 2 | r | reference |
|---|---|---|---|
| hours_watched_per_week | hd_hours_per_week | 0.979 | 0.979 |
| hours_watched_per_week | sports_hours_per_week | 0.947 | 0.947 |
| hours_watched_per_week | channels_watched | 0.938 | 0.938 |
| hd_hours_per_week | sports_hours_per_week | 0.927 | 0.927 |
| hd_hours_per_week | channels_watched | 0.921 | 0.921 |

sports_hours_per_week and channels_watched are just below the line at 0.891.

**(b) Next-cycle spend model** on stayers only: 1,508 training rows and 378 test rows (both match the reference). Alpha was chosen with GridSearchCV(cv=5, scoring='r2') on the training rows only.

| model | best alpha | CV R2 (train) | test R2 | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | - | 0.9941 | 0.993 | 20.16 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Reference for all three: R2 0.993, MAE about 20, RMSE about 25; Ridge alpha 0.01 and Lasso alpha 0.1 match exactly.

**(c) Lasso removes features.** Coefficients set exactly to zero: tenure_months, hours_watched_per_week, channels_watched (matches the reference).

| feature | Lasso coefficient (standardised) |
|---|---|
| monthly_recharge_inr | 269.6 |
| hd_hours_per_week | 30.98 |
| sports_hours_per_week | 23.87 |
| support_calls_90d | -0.93 |
| tenure_months | 0 |
| hours_watched_per_week | 0 |
| channels_watched | 0 |

Total hours move with HD hours (r = 0.98) and sports hours (0.95), and channels with HD hours (0.92), so once HD and sports hours are in the model, total hours and channels repeat what is already there. Monthly recharge alone tracks next-cycle spend at r = 0.99, and tenure's weaker link with spend (0.30) is shared with monthly recharge (0.27) and viewing (0.39), so it adds nothing of its own. The L1 penalty charges for every unit of coefficient whichever correlated feature carries it, so Lasso keeps one member of each redundant group and sets the others to exactly zero.

**(d) Coefficient stability** of hours_watched_per_week over five 80% subsamples:

| subsample (random_state) | LinearRegression | Ridge(alpha=30) |
|---|---|---|
| 0 | -5.731 | 13.26 |
| 1 | -1.712 | 15.554 |
| 2 | -4.839 | 13.581 |
| 3 | -7.736 | 13.024 |
| 4 | -4.733 | 13.786 |

| standard deviation | LinearRegression | Ridge(alpha=30) | reference |
|---|---|---|---|
| ddof=0 (population, the reported figure) | 1.945 | 0.896 | 1.95 / 0.9 |
| ddof=1 (sample) | 2.175 | 1.001 | 2.17 / 1 |

With four viewing columns correlated above 0.9, plain least squares can trade weight between them almost for free, so the coefficient swings with whichever rows it sees even though predictions barely change. Ridge's penalty shares and shrinks the weight across the group, halving the variability; individual coefficients of correlated features should not be read as that one feature's effect.

### Task 4 - Revenue at risk

Next-cycle recharge was predicted for all 480 test subscribers (including leavers) with the tuned Ridge pipeline (alpha 0.01); revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr. Top 15, written to outputs/retention_priority.csv:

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

These 15 subscribers hold INR 8,716.53 of expected revenue at risk, and 12 of them actually churned (reference 12), against a base rate of 21%.

**Test-set caveat.** This list is built from Part B test subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation; in production the same scoring would run on current subscribers whose April outcome is still unknown.

## Part D

### Task 1 - A reliable chat-API client

| demonstration | mine | reference |
|---|---|---|
| mock_llm.post without Authorization header | status 401 | 401 |
| mock_llm.post to a wrong URL | status 404 | 404 |
| call_llm with empty bearer token | raises LLMError 401 after 1 post (no retry) | LLMError 401, 1 post |
| call_llm to a wrong URL | raises LLMError 404 after 1 post (no retry) | LLMError 404, 1 post |
| finish_reason with max_tokens=3 | length; truncation flagged | length; flagged |
| "What is my name?" alone | I do not know your name. | same |
| same question with the earlier turn resent | Your name is Asha. | same |
| 30 requests: successful replies | 30 | 30 |
| rate-limited (429) responses recovered | 3 | 3 |
| total calls to post | 33 | 33 |

The truncated reply was "I am"; the client logs a warning and sets a truncation flag. The model has no memory: each request is independent, so conversation memory means resending earlier turns. The mock answers every 9th post with 429; the client sleeps BASE_DELAY x 2^n (0.05 s for the first retry) and retries at most 3 times, while 400, 401 and 404 are never retried.

**The LLM_MODE=live switch.**

| mode | transport | key |
|---|---|---|
| default | mock_llm.post | dummy token mock-key |
| LLM_MODE=live | requests.post to the OpenRouter chat-completions endpoint | OPENROUTER_API_KEY from the environment or a git-ignored .env |

Setting the environment variable LLM_MODE=live makes the same call_llm send the identical payload with requests.post and the key read from OPENROUTER_API_KEY; nothing else changes. No key is stored in code, .env is listed in .gitignore, and no script in this repository makes a live call.

### Task 2 - Prompt design and few-shot classification

146 readable tickets (four '...' tickets dropped) and 13 few-shot examples, both matching the reference.

| prompt | valid labels (of 146) | correct | accuracy | rate limits recovered | reference correct / accuracy |
|---|---|---|---|---|---|
| weak | 0 | 0 | 0.00% | 18 | 0 / - |
| zero_shot | 146 | 123 | 84.25% | 18 | 123 / 84.25% |
| few_shot | 146 | 142 | 97.26% | 18 | 142 / 97.26% |

The weak prompt never asks for a bare label, so every reply is a sentence (for example "This looks like a cancellation ticket because the customer mentions cancel.") and none can be scored. Naming the four labels and asking for only the label makes every reply valid; the 13 examples then add vocabulary the keyword rules miss. outputs/ticket_classification.csv has 146 rows.

Tickets the few-shot prompt still gets wrong (4, reference 4):

| ticket_id | text | true | predicted |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

What they share: each mentions two intents, and the classifier follows the intent whose words weigh more instead of the one the customer wants resolved; it also cannot read negation. Fix: add few-shot examples that deliberately contain two intents and are labelled by the main request, state the rule in the system prompt ("if several issues are mentioned, label the action the customer is asking for"), and route tickets that still carry two strong intents to a human.

**When chain-of-thought is worth it.** It pays for its extra tokens when the answer needs several reasoning steps, such as weighing conflicting intents, applying multi-condition policy rules or doing arithmetic. Here each ticket maps to one of four labels mostly by key words, few-shot already reaches 97%, and at 146 or more calls per run the longer replies would multiply token cost and break the bare-label format for almost no gain.

### Task 3 - Validated structured extraction

Pydantic on three hand-made inputs (all match the reference):

| input | result | field | error type / effect |
|---|---|---|---|
| urgency='3' | accepted | urgency | coerced to int 3 |
| urgency=9 | ValidationError | urgency | less_than_equal |
| category='refund' | ValidationError | category | literal_error |

The chain is ChatPromptTemplate, then a RunnableLambda around call_llm, then PydanticOutputParser; the human message is exactly the ticket text, and on failure the exact reply and error are sent back in a VALIDATION ERROR retry message.

| outcome (150 tickets) | mine | reference |
|---|---|---|
| valid on the first attempt | 118 | 118 |
| valid after one retry | 28 | 28 |
| valid after two retries | 0 | 0 |
| manual_review | 4 | 4 |
| first-attempt failures | 32 | 32 |
| not valid JSON: chatty prose around the record | 12 | 12 |
| not valid JSON: unreadable ticket | 4 | 4 |
| schema break: urgency 7 (outside 1-5) | 6 | 6 |
| schema break: category outside the list | 10 | 10 |
| rate limits recovered | 23 | 23 |
| valid records | 146 | 146 |
| wants_refund true | 31 | 31 |
| null subscriber_id | 75 | 75 |

Valid records by category: billing 51, signal 48, plan_change 28, cancellation 19. The manual_review tickets are T0018, T0059, T0104 and T0141, all unreadable '...' tickets.

**What production does with manual_review tickets.** They are never dropped or guessed: each is stored with its raw text, status manual_review and the last validation error, and placed in a human agent queue. The agent fills the fields (here they would contact the subscriber, since the text is unreadable), the corrected record is saved through the same TicketRecord schema, and the manual_review rate and failure kinds are monitored so a rising count flags a prompt or model regression.

### Task 4 - Retrieval-augmented policy assistant

16 evaluation questions, 12 answerable (both match the reference).

**(a) Chunking at size 400, overlap 60:** 13 chunks in total (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2), all matching the reference. Chunk starts for recharge_and_refund_policy.txt (971 characters): 0, 340, 680.

**(b) Store:** 13 chunks in an in-memory Chroma collection with cosine distance (similarity = 1 - distance), embedded with SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2).

**(c) Retrieval:**

| figure | mine | reference |
|---|---|---|
| answerable: correct file in top 3 (of 12) | 12 | 12 |
| answerable: top-1 file correct (of 12) | 12 | 12 |
| answerable top-1 similarity min / max / mean | 0.334 / 0.6366 / 0.5135 | 0.334 / 0.637 / 0.51 |
| unanswerable top-1 similarity (cricket, recipe, student discount, roaming) | 0.0694 / -0.0466 / 0.2954 / 0.3037 | 0.069 / -0.047 / 0.295 / 0.304 |
| keyword baseline: top-1 correct (of 12) | 9 | 9 |

The keyword baseline misses the deducted-top-up question and the automatic-payment question (both sent to cancellation_policy.txt) and the cheaper-pack question (sent to retention_offers_policy.txt). Semantic search wins because questions use customers' words ("top-up", "cheaper pack", "picture keeps breaking up", "likely to leave") while the policies use company terms ("recharge", "downgrade", "pixelation", "High churn risk"), so word overlap is small and often misleading, whereas the embedding model places paraphrases close together. The closest unanswerable question is "Is international roaming available on the mobile app?" (0.304, nearest chunk from plan_change_policy.txt): it is phrased like a real service question about availability and the app, which the policies do discuss, but nothing covers roaming. "Does the company offer a student discount?" is almost as close (0.295) because "discount" appears in the retention offers policy.

**(d) Threshold and grounded answers.**

| figure | mine | reference |
|---|---|---|
| threshold (midpoint of my own numbers) | 0.3188 | 0.32 |
| margin between the two ranges | 0.0303 | 0.03 |
| questions on the wrong side of the threshold | 0 | 0 |
| grounded answers containing the expected fact (of 12) | 12 | 12 |
| unanswerable questions given the fallback (of 4) | 4 | 4 |
| unanswerable questions answered without a model call | 4 | 4 |
| distinct ungrounded answers (of 16) | 1 | 1 |
| ungrounded answers containing the fact (of 12) | 0 | 0 |

Threshold = (0.3340 + 0.3037) / 2 = 0.3188. **The margin is thin:** the gap between the weakest answerable question and the strongest unanswerable one is only 0.0303, so each side has about 0.015 of headroom, and a different embedding build or a reworded question could move a borderline case across it. The threshold is also calibrated on the same 16 questions it is evaluated on, so this separation is optimistic. Below the threshold the assistant returns "I don't have enough information to answer that." without calling the model. Without retrieval, every answer is the same invented sentence: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."

Grounded answers (all 12 contain the expected fact; outputs/rag_eval.csv has 16 rows):

| question | expected fact |
|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | 5 working days |
| I paid cash at a shop and need my money returned. How long does that take? | 10 working days |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | 24 hours |
| What happens if my automatic payment does not go through? | twice |
| Can I switch to a cheaper pack right away? | next billing cycle |
| How many extra channel packs can I keep at once? | maximum of 3 |
| What does it cost to get an HD capable box if I am on a Standard plan? | INR 250 |
| Which discount does a long-term subscriber who is likely to leave get? | 15 percent |
| Can a customer take two offers back to back? | 180 days |
| My picture keeps breaking up and freezing. What will the company do first? | 2 hours |
| How soon does an engineer visit a Premium customer's home? | 24 hours |
| What is the fee for not sending the set top box back after closing the account? | INR 1,000 |

**(e) Chunk size 200 / overlap 30.**

| figure | 400 / 60 | 200 / 30 | reference (400 / 200) |
|---|---|---|---|
| chunks | 13 | 25 | 13 / 25 |
| expected fact in the top-3 chunks (of 12) | 12 | 11 | 12 / 11 |
| grounded answers containing the fact (of 12) | 12 | 8 | 12 / 8 |

At 200 characters with only 30 of overlap, most policy sentences are cut at a chunk boundary, so the words that match the question and the number that answers it land in different chunks: for the automatic-payment question the chunk holding "twice" no longer ranks in the top 3. Even when the fact is retrieved, the answer is often built from a truncated fragment that has lost its number, so 4 of 12 answers miss the fact although 11 of 12 facts were in the context.

### Task 5 - The Retention Copilot

| figure | mine | reference |
|---|---|---|
| subscribers in retention_priority.csv | 15 | 15 |
| re-scored probabilities agreeing with the file to 4 decimals | 15 | 15 |
| valid and consistent briefs | 15 | 15 |
| schema valid / subscriber_id matches / risk_band matches | 15 / 15 / 15 | 15 / 15 / 15 |
| policy_source is a real file / is retention_offers_policy.txt | 15 / 15 | 15 / 15 |
| action follows the rule | 15 | 15 |

Every brief parsed on the first attempt; the client recovered 1 rate-limited call. Feature rows come from SQL on data/tataplay.db through features.build_feature_table, the same function Part B trained with; SQLite None values are converted to NaN before scoring, and n_failed_6m is also counted with a SQL COALESCE(SUM(...), 0) and asserted equal. outputs/retention_briefs.jsonl holds one line per subscriber with the facts and the validated brief.

| count | mine | reference |
|---|---|---|
| risk_band High | 14 | 13 |
| risk_band Medium | 1 | 2 |
| risk_band Low | 0 | 0 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 | 4 |
| Offer a free add-on pack for 2 months. | 6 | 5 |
| No retention offer applies; keep monitoring the account. | 1 | 2 |

**Retention rule** (verified from retention_offers_policy.txt; risk_band is High at probability 0.40 or more, Medium at 0.20 or more, otherwise Low):

| risk_band | condition | recommended action |
|---|---|---|
| High | 3 or more failed recharges in 6 months | auto-renew setup call and 7 day grace extension |
| High | otherwise, tenure of 12 months or more | loyalty discount of 15 percent on the next three recharges |
| High | otherwise | free add-on pack for 2 months |
| Medium or Low | any | no retention offer |

**Near the cut-off (probability 0.35 to 0.45):**

| subscriber_id | probability | band | tenure | failed recharges | action |
|---|---|---|---|---|---|
| TP02317 | 0.4429 | High | 34 | 2 | loyalty discount 15 percent |
| TP01548 | 0.3662 | Medium | 34 | 2 | no retention offer |
| TP01015 | 0.4021 | High | 16 | 2 | loyalty discount 15 percent |
| TP00447 | 0.4435 | High | 1 | 0 | free add-on pack |

**Why the band and offer counts differ from the reference.** The reference counts (13 High / 2 Medium; 4 / 4 / 5 / 2 offers) come from the reference random forest and are illustrative. TP01015 sits on the 0.40 High cut-off; in this build its probability is 0.4021, only 0.0021 above the line, so it is High and receives the 15 percent discount, giving 14 High / 1 Medium, the alternative the brief itself anticipates. The offer counts also depend on which 15 subscribers this build's Part B model ranks into the priority list and on their tenure and failed-recharge counts, which is why the free add-on count is 6 and the no-offer count is 1. A tiny change in probability between library builds moves a subscriber across the 0.40 line and changes the offer; what matters, and what holds for all 15, is that each brief follows the rule for its own probability, tenure and failed recharges.

Per subscriber:

| subscriber_id | p | band | tenure | failed | segment | action (rule = actual) |
|---|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium | setup call |
| TP02346 | 0.727 | High | 52 | 4 | Premium | setup call |
| TP02228 | 0.5828 | High | 22 | 1 | Premium | discount 15% |
| TP00923 | 0.5319 | High | 46 | 1 | Premium | discount 15% |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk | free add-on |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk | free add-on |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk | free add-on |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk | free add-on |
| TP00188 | 0.6572 | High | 38 | 3 | Loyal Mainstream | setup call |
| TP02317 | 0.4429 | High | 34 | 2 | Premium | discount 15% |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium | no offer |
| TP01015 | 0.4021 | High | 16 | 2 | Premium | discount 15% |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk | free add-on |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk | free add-on |
| TP02113 | 0.7454 | High | 50 | 3 | Loyal Mainstream | setup call |

Every brief cites retention_offers_policy.txt as its source.

## Limitations and Next Steps

### Limitations

1. **Synthetic data.** All 2,400 subscribers, 12,985 recharges, 150 tickets and 5 policies come from generate_data.py. Relationships such as support calls driving churn are built into the generator, so the near-perfect spend model (test R2 0.993) and the clean segments are likely to look better here than on real exports.
2. **A single time window.** The churn model is trained and tested on one snapshot (features as of 2026-03-31, churn in April 2026). There is no check that it holds for later months, seasonal effects or a changing plan mix, and the train / validation / test split is random rather than out-of-time.
3. **A deterministic mock instead of a real model.** Every Part D result (84.25% and 97.26% classification accuracy, 118 first-attempt extractions, 12 of 12 grounded answers, 15 valid briefs) measures the pipeline against mock_llm.py's keyword rules. A real model would make different and less predictable mistakes, and these numbers say nothing about its accuracy, cost or latency.
4. **The priority list is built on test subscribers with known outcomes.** The 15 subscribers in outputs/retention_priority.csv, and the 12 of 15 who churned, come from the Part B test set, so the list demonstrates the method rather than a forward-looking evaluation.
5. **A thin retrieval threshold margin.** The 0.3188 threshold separates answerable from unanswerable questions by only 0.0303 and was calibrated on the same 16 questions it is evaluated on; a reworded question or another embedding build could cross it in either direction.
6. **TP01015 sits on the 0.40 cut-off.** Its probability of 0.4021 decides whether it gets a 15 percent discount or no offer, so a tiny model change flips both its band and its offer; a hard cut-off treats 0.399 and 0.401 as completely different customers.
7. **A small policy corpus.** Five short policies make 13 chunks, so top-3 retrieval covers almost a quarter of the corpus and retrieval is easy; the evaluation set has only 12 answerable and 4 unanswerable questions.
8. **Close model choice.** The random forest was selected on a validation cost only INR 3,300 below the logistic regression, which then cost INR 3,900 less on test, so the two models are effectively tied on this data.

### Next steps

1. Re-train and evaluate on rolling monthly snapshots with an out-of-time test month, and track cost per month to detect drift.
2. Score the current subscriber base each cycle to produce a forward-looking priority list, then measure the offer outcome with a holdout group that receives no offer, so retention lift is measured rather than assumed.
3. Run the classifier, extraction and brief writer against a real hosted model through LLM_MODE=live on a labelled sample, and compare accuracy, manual_review rate, token cost and latency with the mock baseline.
4. Grow the policy evaluation set to at least 100 questions with many paraphrases and out-of-scope questions, recalibrate the threshold on a separate calibration split, and consider a reranker or hybrid keyword plus embedding search.
5. Replace the hard 0.40 cut-off with a review band (for example 0.35 to 0.45) whose subscribers go to an agent, and recalibrate the forest's probabilities before applying the policy bands.
6. Add multi-intent examples and an explicit main-request rule to the classifier prompt, and route two-intent tickets to a human.
7. Index the full policy library with version metadata, so briefs cite the policy version they used and answers can be audited.
