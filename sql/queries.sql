-- Q1 revenue by plan (successful recharges only)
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

-- Q2 subscribers who never successfully recharged
SELECT s.subscriber_id, s.city, s.plan_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN (SELECT recharge_id, subscriber_id FROM recharges WHERE status = 'success') AS r
       ON r.subscriber_id = s.subscriber_id
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3 ranking of total successful recharge amount within each city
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

-- Q4 running total of successful recharges for subscriber TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
