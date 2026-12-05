# Part A - SQLite database and queries

SQLite version 3.45.1 (window functions need 3.25 or newer).

data/tataplay.db tables: subscribers (2400 rows), recharges (12985 rows), plans (6 rows). Every query uses only recharges with status = 'success'.

## Q1 - Revenue by plan

| plan_name | revenue_inr | avg_amount_inr | subscribers |
|---|---|---|---|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.6 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.3 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

| figure | got | reference | match |
|---|---|---|---|
| Q1 plan order by revenue | Premium > Standard > Standard HD > Premium Plus > Basic > Basic Lite | Premium > Standard > Standard HD > Premium Plus > Basic > Basic Lite | yes |
| Q1 Premium revenue | 1471199 | 1471199 | yes |
| Q1 Premium avg amount | 860.35 | 860.35 | yes |
| Q1 Premium distinct subscribers | 339 | 339 | yes |
| Q1 Standard revenue | 1323622 | 1323622 | yes |
| Q1 Standard avg amount | 492.6 | 492.6 | yes |
| Q1 Standard distinct subscribers | 559 | 559 | yes |
| Q1 Standard HD revenue | 1283471 | 1283471 | yes |
| Q1 Standard HD avg amount | 645.61 | 645.61 | yes |
| Q1 Standard HD distinct subscribers | 407 | 407 | yes |
| Q1 Premium Plus revenue | 1262398 | 1262398 | yes |
| Q1 Premium Plus avg amount | 1075.3 | 1075.3 | yes |
| Q1 Premium Plus distinct subscribers | 228 | 228 | yes |
| Q1 Basic revenue | 782554 | 782554 | yes |
| Q1 Basic avg amount | 326.61 | 326.61 | yes |
| Q1 Basic distinct subscribers | 493 | 493 | yes |
| Q1 Basic Lite revenue | 334329 | 334329 | yes |
| Q1 Basic Lite avg amount | 224.83 | 224.83 | yes |
| Q1 Basic Lite distinct subscribers | 298 | 298 | yes |

Pandas cross-check of one row (merge the clean CSVs, then groupby plan_name):

| figure | got | reference | match |
|---|---|---|---|
| pandas Premium revenue = SQL | 1471199 | 1471199 | yes |
| pandas Premium avg = SQL | 860.35 | 860.35 | yes |
| pandas Premium subscribers = SQL | 339 | 339 | yes |

## Q2 - Subscribers who never successfully recharged

| figure | got | reference | match |
|---|---|---|---|
| Q2 subscribers with no successful recharge | 76 | 76 | yes |
| Q2 of whom tenure_months = 0 | 68 | 68 | yes |

Tenure of these subscribers: 0 months: 68, 1 months: 7, 2 months: 1.

An INNER JOIN keeps only subscribers who have at least one matching successful recharge, so these 76 subscribers would simply not appear in the result, with no error or warning. Any count or average built on that join would describe only paying subscribers and silently drop the newest and most at-risk accounts, which is why the LEFT JOIN with an IS NULL filter is needed to find them.

## Q3 - Ranking within a city

| city | RANK() = 1 | DENSE_RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|---|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

| figure | got | reference | match |
|---|---|---|---|
| Q3 Bengaluru subscribers with RANK() = 1 | 10 | 10 | yes |
| Q3 Chennai subscribers with RANK() = 1 | 10 | 10 | yes |
| Q3 Delhi subscribers with RANK() = 1 | 5 | 5 | yes |
| Q3 Hyderabad subscribers with RANK() = 1 | 5 | 5 | yes |
| Q3 Kolkata subscribers with RANK() = 1 | 2 | 2 | yes |
| Q3 Mumbai subscribers with RANK() = 1 | 6 | 6 | yes |
| Q3 Pune subscribers with RANK() = 1 | 4 | 4 | yes |
| Q3 ROW_NUMBER() = 1 is exactly 1 in every city | True | True | yes |

Kolkata, first four rows:

| subscriber_id | total | rnk | dense_rnk | row_num |
|---|---|---|---|---|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

| figure | got | reference | match |
|---|---|---|---|
| Q3 Kolkata row TP00074 | ('TP00074', 6876, 1, 1, 1) | ('TP00074', 6876, 1, 1, 1) | yes |
| Q3 Kolkata row TP00917 | ('TP00917', 6876, 1, 1, 2) | ('TP00917', 6876, 1, 1, 2) | yes |
| Q3 Kolkata row TP00143 | ('TP00143', 6582, 3, 2, 3) | ('TP00143', 6582, 3, 2, 3) | yes |
| Q3 Kolkata row TP01355 | ('TP01355', 6582, 3, 2, 4) | ('TP01355', 6582, 3, 2, 4) | yes |

For "the top spender per city" RANK() is the right choice, because it keeps every tied top spender and its numbers match real positions; ROW_NUMBER() arbitrarily drops tied subscribers (in Kolkata TP00917, who spent the same INR 6,876 as TP00074, gets row number 2 and is left out), and DENSE_RANK() returns the same rank-1 set but stops matching real positions after a tie (TP00143 shows as 2nd although two people spent more), so any top-N list built on it is wrong.

## Q4 - Running total for TP00010

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

| figure | got | reference | match |
|---|---|---|---|
| Q4 rows | 5 | 5 | yes |
| Q4 final running total | 2490 | 2490 | yes |

## Queries (sql/queries.sql)

Q1:

```sql
SELECT p.plan_name,
       SUM(r.amount_inr)               AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)     AS avg_amount_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans       AS p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;
```

Q2:

```sql
SELECT s.subscriber_id, s.city, s.plan_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN (SELECT recharge_id, subscriber_id FROM recharges WHERE status = 'success') AS r
       ON r.subscriber_id = s.subscriber_id
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;
```

Q3:

```sql
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT city, subscriber_id, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_num
FROM totals
ORDER BY city, row_num;
```

Q4:

```sql
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
```
