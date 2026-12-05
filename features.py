"""Shared feature definitions for the churn model (Part B), reused by copilot.py in Part D.

Builds the modelling table (subscriber columns + three recharge features as of the snapshot date) and the
leakage-safe preprocessor. Nothing here is fitted: the preprocessor must be fitted on training rows only.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAPSHOT = pd.Timestamp("2026-03-31")          # observation window ends here; churn is measured in April 2026

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]   # not known at prediction time: never features
TARGET = "churned"


def recharge_features(recharges_df):
    """Per subscriber_id: n_success_6m, n_failed_6m and recency_days (days from SNAPSHOT to the last successful
    recharge; NaN if the subscriber has no successful recharge). Clean recharges already cover only the 6 months
    to the snapshot (2025-10-01 .. 2026-03-28)."""
    r = recharges_df.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAPSHOT]
    status = r["status"].str.lower()
    out = pd.DataFrame({
        "n_success_6m": (status == "success").groupby(r["subscriber_id"]).sum(),
        "n_failed_6m": (status == "failed").groupby(r["subscriber_id"]).sum(),
    })
    last_ok = r[status == "success"].groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (SNAPSHOT - last_ok).dt.days
    out.index.name = "subscriber_id"
    return out.reset_index()


def build_feature_table(subscribers_df, recharges_df):
    """Left-join the recharge features onto every subscriber. Subscribers without recharge rows get 0 for both
    counts; recency_days stays NaN (imputed later inside the pipeline, after the split)."""
    table = subscribers_df.merge(recharge_features(recharges_df), on="subscriber_id", how="left")
    for c in ("n_success_6m", "n_failed_6m"):
        table[c] = table[c].fillna(0).astype(int)
    table["recency_days"] = table["recency_days"].astype(float)
    return table


def build_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Unfitted ColumnTransformer: median-impute + scale numerics; most-frequent-impute + one-hot categoricals."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, list(numeric)), ("cat", cat, list(categorical))])
