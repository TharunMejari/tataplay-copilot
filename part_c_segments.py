"""Part C tasks 1-2: K-means segments on tenure, weekly hours and monthly recharge; profile, name and assign.

Run from the repo root (after part_a_clean.py):  python part_c_segments.py
The churn label is used only to describe the segments, never to build them.
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from report_utils import Report

CLEAN = os.path.join("data", "clean")
OUT = "outputs"
SEED = 42
FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
K_RANGE = range(2, 9)
K_FINAL = 4
INERTIA_TOL, SIL_TOL = 0.05, 0.03      # ±5% (relative) on inertia, ±0.03 on silhouette
REF_KSWEEP = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343),
              6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}
NEW_SUB = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}
ACTIONS = {
    "Premium": "Protect and upsell: priority service line, early access to new channels and add-on bundles.",
    "At-Risk": "Early-life rescue: onboarding call, first-cycle discount and auto-renew nudge before the next recharge.",
    "Budget Light Viewers": "Keep the cost low: offer a cheaper plan or annual prepay saving instead of letting them lapse.",
    "Loyal Mainstream": "Reward loyalty: tenure-based perks and a guided upgrade to HD or a sports add-on.",
}


def load():
    """Read the 2,400 clean subscribers."""
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    assert len(subs) == 2400 and subs[FEATURES].notna().all().all()
    return subs


def task1_ksweep(rep, X):
    """Fit K-means for K=2..8, report inertia and silhouette, and explain the choice of K."""
    rep.h("Task 1 - Cluster with K-means")
    rep.p(f"Features: {', '.join(FEATURES)} of all 2,400 clean subscribers, standardised with StandardScaler. "
          f"KMeans(n_clusters=K, n_init=10, random_state={SEED}) for K = 2..8.")
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        rows.append({"K": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(X, km.labels_), 3)})
    sweep = pd.DataFrame(rows)
    sweep["inertia drop vs K-1"] = (-sweep["inertia"].diff()).round(1).fillna(0)
    rep.table(sweep)
    rep.h("Reference checks", 3)
    for r in rows:
        ref_i, ref_s = REF_KSWEEP[r["K"]]
        rep.check(f"K={r['K']} inertia", r["inertia"], ref_i, tol=round(INERTIA_TOL * ref_i, 1))
        rep.check(f"K={r['K']} silhouette", r["silhouette"], ref_s, tol=SIL_TOL)

    drops = sweep.set_index("K")["inertia drop vs K-1"]
    rep.h("Elbow reading and choice of K", 3)
    rep.p(f"Inertia falls by {drops[3]:.0f} from K=2 to 3 and {drops[4]:.0f} from 3 to 4, then by only "
          f"{drops[5]:.0f}, {drops[6]:.0f}, {drops[7]:.0f} and {drops[8]:.0f}: the curve bends around K=4, after "
          f"which each extra cluster buys less. Silhouette is almost flat across K=3..6 (0.34-0.35), so it does "
          f"not separate the candidates {{3, 4, 5}}; K=4 sits at the elbow and gives four segments the retention "
          f"desk can act on (a clear Premium group and a clear early-tenure At-Risk group). **Chosen K = {K_FINAL}.**")
    rep.p("K=8 always has lower inertia than K=2 because inertia is the within-cluster sum of squared distances, "
          "and adding centroids can only shrink every point's distance to its nearest one (at worst it stays the "
          "same), so inertia falls monotonically toward 0 as K grows. K=2 has the best silhouette here because "
          "the data splits most cleanly into two broad groups (roughly high-spend heavy viewers vs the rest), and "
          "a coarse split leaves each point far from the other cluster; finer splits cut through dense regions "
          "and put neighbours in different clusters. Neither fact alone picks K: inertia always prefers more "
          "clusters and silhouette here prefers a split too coarse to act on, so K is chosen by the elbow, the "
          "silhouette together and whether the segments make business sense.")
    return sweep


def name_segments(profile):
    """Name segments from their profile: highest recharge -> Premium, highest churn -> At-Risk, the rest by spend."""
    names = {}
    names[profile["mean_monthly_recharge_inr"].idxmax()] = "Premium"
    at_risk = profile["churn_rate"].idxmax()
    assert at_risk not in names, "Premium and At-Risk fall on the same segment"
    names[at_risk] = "At-Risk"
    rest = profile.drop(index=list(names)).sort_values("mean_monthly_recharge_inr")
    assert len(rest) == 2, "naming rules are written for K=4"
    names[rest.index[0]] = "Budget Light Viewers"     # lowest spend, fewest hours
    names[rest.index[1]] = "Loyal Mainstream"         # long tenure, mid spend, steady viewing
    return names


def task2_profile(rep, subs, X, scaler):
    """Profile, name and act on each K=4 segment, assign a new subscriber by hand, write outputs/segments.csv."""
    rep.h(f"Task 2 - Profile, name and assign (K = {K_FINAL})")
    km = KMeans(n_clusters=K_FINAL, n_init=10, random_state=SEED).fit(X)
    subs = subs.assign(segment_id=km.labels_)
    g = subs.groupby("segment_id")
    profile = pd.DataFrame({"size": g.size(),
                            "mean_tenure_months": g["tenure_months"].mean(),
                            "mean_hours_per_week": g["hours_watched_per_week"].mean(),
                            "mean_monthly_recharge_inr": g["monthly_recharge_inr"].mean(),
                            "churn_rate": g["churned"].mean()})
    names = name_segments(profile)
    profile.insert(0, "segment_name", profile.index.map(names))
    profile["recommended_action"] = profile["segment_name"].map(ACTIONS)
    shown = profile.copy()
    for c in ["mean_tenure_months", "mean_hours_per_week"]:
        shown[c] = shown[c].round(1)
    shown["mean_monthly_recharge_inr"] = shown["mean_monthly_recharge_inr"].round(0).astype(int)
    shown["churn_rate"] = (shown["churn_rate"] * 100).round(1).astype(str) + "%"
    rep.table(shown, index=True)
    rep.p("Cluster numbers (segment_id) are only labels with no order: re-running K-means with another seed can "
          "permute them. The names come from the profile, not the number: highest mean monthly recharge -> "
          "Premium, highest churn rate -> At-Risk; of the other two, the lower-spend, low-viewing group is Budget "
          "Light Viewers and the long-tenure, mid-spend group is Loyal Mainstream. The churn label only describes "
          "the segments; it was not a clustering input.")

    rep.h("Reference checks", 3)
    rep.check("segment sizes (sorted)", sorted(profile["size"].tolist()), sorted([593, 543, 480, 784]))
    ar, pr = profile[profile.segment_name == "At-Risk"].iloc[0], profile[profile.segment_name == "Premium"].iloc[0]
    rep.check("At-Risk size", int(ar["size"]), 784)
    rep.check("At-Risk mean tenure", round(ar["mean_tenure_months"], 2), 6.3, tol=0.3)
    rep.check("At-Risk churn rate", round(ar["churn_rate"], 3), 0.33, tol=0.02)
    rep.check("Premium size", int(pr["size"]), 480)
    rep.check("Premium mean monthly recharge", round(pr["mean_monthly_recharge_inr"], 1), 942, tol=20)
    rep.check("Premium churn rate", round(pr["churn_rate"], 3), 0.11, tol=0.02)

    # ---- assign a new subscriber by hand
    rep.h("Assigning a new subscriber by hand", 3)
    new = pd.DataFrame([NEW_SUB])[FEATURES]
    z = scaler.transform(new)[0]
    dists = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))      # Euclidean distance to every centroid
    order = np.argsort(dists)
    nearest = int(order[0])
    predicted = int(km.predict(scaler.transform(new))[0])
    assert nearest == predicted, f"hand computation ({nearest}) disagrees with kmeans.predict ({predicted})"
    rep.p(f"New subscriber: tenure {NEW_SUB['tenure_months']} months, {NEW_SUB['hours_watched_per_week']} hours per "
          f"week, monthly recharge INR {NEW_SUB['monthly_recharge_inr']}. Scaled with the fitted scaler: "
          f"[{', '.join(f'{v:.3f}' for v in z)}]. Distance = sqrt(sum((z - centroid)^2)) computed with numpy:")
    dt = pd.DataFrame({"segment_id": range(K_FINAL), "segment_name": [names[i] for i in range(K_FINAL)],
                       "distance": dists.round(3)}).sort_values("distance")
    rep.table(dt)
    print("distances to centroids:")
    for i in order:
        print(f"  segment {i} ({names[i]}): {dists[i]:.3f}")
    rep.p(f"Nearest centroid: segment {nearest} (**{names[nearest]}**); kmeans.predict returns segment {predicted} "
          f"- they agree (asserted in code).")
    rep.check("nearest segment name", names[nearest], "At-Risk")
    rep.check("hand nearest == kmeans.predict", nearest == predicted, True)
    rep.check("nearest distance", round(float(dists[order[0]]), 3), 0.15, tol=0.05)
    rep.check("second-nearest distance", round(float(dists[order[1]]), 3), 1.7, tol=0.1)

    # ---- write outputs/segments.csv
    os.makedirs(OUT, exist_ok=True)
    seg = subs[["subscriber_id", "segment_id"]].assign(segment_name=subs["segment_id"].map(names))
    seg = seg.sort_values("subscriber_id").reset_index(drop=True)
    seg.to_csv(os.path.join(OUT, "segments.csv"), index=False)
    rep.p("Wrote `outputs/segments.csv` (subscriber_id, segment_id, segment_name).")
    rep.check("segments.csv rows", len(seg), 2400)
    rep.check("segments.csv columns", ",".join(seg.columns), "subscriber_id,segment_id,segment_name")


def main():
    """Run Part C tasks 1-2 and write reports/part_c_segments.md."""
    rep = Report("part_c_segments", "Part C - Segments (K-means)")
    subs = load()
    scaler = StandardScaler().fit(subs[FEATURES])
    X = scaler.transform(subs[FEATURES])
    task1_ksweep(rep, X)
    task2_profile(rep, subs, X, scaler)
    rep.write()


if __name__ == "__main__":
    main()
