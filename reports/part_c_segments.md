# Part C - Segments (K-means)

## Task 1 - Cluster with K-means

Features: tenure_months, hours_watched_per_week, monthly_recharge_inr of all 2,400 clean subscribers, standardised with StandardScaler. KMeans(n_clusters=K, n_init=10, random_state=42) for K = 2..8.

| K | inertia | silhouette | inertia drop vs K-1 |
|---|---|---|---|
| 2 | 3728.2 | 0.42 | 0 |
| 3 | 2813 | 0.346 | 915.2 |
| 4 | 2193.9 | 0.34 | 619.1 |
| 5 | 1781.1 | 0.343 | 412.8 |
| 6 | 1502.5 | 0.344 | 278.6 |
| 7 | 1292.8 | 0.364 | 209.7 |
| 8 | 1191.4 | 0.336 | 101.4 |

### Reference checks

| figure | got | reference | match |
|---|---|---|---|
| K=2 inertia | 3728.2 | 3728.2 (±186.4) | yes |
| K=2 silhouette | 0.42 | 0.42 (±0.03) | yes |
| K=3 inertia | 2813 | 2813 (±140.7) | yes |
| K=3 silhouette | 0.346 | 0.346 (±0.03) | yes |
| K=4 inertia | 2193.9 | 2193.9 (±109.7) | yes |
| K=4 silhouette | 0.34 | 0.34 (±0.03) | yes |
| K=5 inertia | 1781.1 | 1781.1 (±89.1) | yes |
| K=5 silhouette | 0.343 | 0.343 (±0.03) | yes |
| K=6 inertia | 1502.5 | 1502.5 (±75.1) | yes |
| K=6 silhouette | 0.344 | 0.344 (±0.03) | yes |
| K=7 inertia | 1292.8 | 1292.8 (±64.6) | yes |
| K=7 silhouette | 0.364 | 0.364 (±0.03) | yes |
| K=8 inertia | 1191.4 | 1191.4 (±59.6) | yes |
| K=8 silhouette | 0.336 | 0.336 (±0.03) | yes |

### Elbow reading and choice of K

Inertia falls by 915 from K=2 to 3 and 619 from 3 to 4, then by only 413, 279, 210 and 101: the curve bends around K=4, after which each extra cluster buys less. Silhouette is almost flat across K=3..6 (0.34-0.35), so it does not separate the candidates {3, 4, 5}; K=4 sits at the elbow and gives four segments the retention desk can act on (a clear Premium group and a clear early-tenure At-Risk group). **Chosen K = 4.**

K=8 always has lower inertia than K=2 because inertia is the within-cluster sum of squared distances, and adding centroids can only shrink every point's distance to its nearest one (at worst it stays the same), so inertia falls monotonically toward 0 as K grows. K=2 has the best silhouette here because the data splits most cleanly into two broad groups (roughly high-spend heavy viewers vs the rest), and a coarse split leaves each point far from the other cluster; finer splits cut through dense regions and put neighbours in different clusters. Neither fact alone picks K: inertia always prefers more clusters and silhouette here prefers a split too coarse to act on, so K is chosen by the elbow, the silhouette together and whether the segments make business sense.

## Task 2 - Profile, name and assign (K = 4)

| segment_id | segment_name | size | mean_tenure_months | mean_hours_per_week | mean_monthly_recharge_inr | churn_rate | recommended_action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Keep the cost low: offer a cheaper plan or annual prepay saving instead of letting them lapse. |
| 1 | Loyal Mainstream | 543 | 34.2 | 22.2 | 560 | 13.4% | Reward loyalty: tenure-based perks and a guided upgrade to HD or a sports add-on. |
| 2 | Premium | 480 | 34.2 | 33.6 | 942 | 10.6% | Protect and upsell: priority service line, early access to new channels and add-on bundles. |
| 3 | At-Risk | 784 | 6.3 | 14.9 | 514 | 32.8% | Early-life rescue: onboarding call, first-cycle discount and auto-renew nudge before the next recharge. |

Cluster numbers (segment_id) are only labels with no order: re-running K-means with another seed can permute them. The names come from the profile, not the number: highest mean monthly recharge -> Premium, highest churn rate -> At-Risk; of the other two, the lower-spend, low-viewing group is Budget Light Viewers and the long-tenure, mid-spend group is Loyal Mainstream. The churn label only describes the segments; it was not a clustering input.

### Reference checks

| figure | got | reference | match |
|---|---|---|---|
| segment sizes (sorted) | [480, 543, 593, 784] | [480, 543, 593, 784] | yes |
| At-Risk size | 784 | 784 | yes |
| At-Risk mean tenure | 6.32 | 6.3 (±0.3) | yes |
| At-Risk churn rate | 0.328 | 0.33 (±0.02) | yes |
| Premium size | 480 | 480 | yes |
| Premium mean monthly recharge | 942.3 | 942 (±20) | yes |
| Premium churn rate | 0.106 | 0.11 (±0.02) | yes |

### Assigning a new subscriber by hand

New subscriber: tenure 4 months, 15 hours per week, monthly recharge INR 520. Scaled with the fitted scaler: [-1.206, -0.323, -0.143]. Distance = sqrt(sum((z - centroid)^2)) computed with numpy:

| segment_id | segment_name | distance |
|---|---|---|
| 3 | At-Risk | 0.153 |
| 0 | Budget Light Viewers | 1.708 |
| 1 | Loyal Mainstream | 2.094 |
| 2 | Premium | 3.117 |

Nearest centroid: segment 3 (**At-Risk**); kmeans.predict returns segment 3 - they agree (asserted in code).

| figure | got | reference | match |
|---|---|---|---|
| nearest segment name | At-Risk | At-Risk | yes |
| hand nearest == kmeans.predict | True | True | yes |
| nearest distance | 0.153 | 0.15 (±0.05) | yes |
| second-nearest distance | 1.708 | 1.7 (±0.1) | yes |

Wrote `outputs/segments.csv` (subscriber_id, segment_id, segment_name).

| figure | got | reference | match |
|---|---|---|---|
| segments.csv rows | 2400 | 2400 | yes |
| segments.csv columns | subscriber_id,segment_id,segment_name | subscriber_id,segment_id,segment_name | yes |
