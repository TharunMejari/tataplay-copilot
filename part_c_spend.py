"""Part C tasks 3-4: collinearity, a next-cycle spend model (LinearRegression / Ridge / Lasso), coefficient
stability, and the revenue-at-risk priority list for the Part B test subscribers.

Run from the repo root (after part_b_churn.py and part_c_segments.py):  python part_c_spend.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from report_utils import Report

CLEAN = os.path.join("data", "clean")
OUT = "outputs"
SEED = 42
TOL = 0.03
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
REF_CORR = {("hours_watched_per_week", "hd_hours_per_week"): 0.979,
            ("hours_watched_per_week", "sports_hours_per_week"): 0.947,
            ("hours_watched_per_week", "channels_watched"): 0.938,
            ("hd_hours_per_week", "sports_hours_per_week"): 0.927,
            ("hd_hours_per_week", "channels_watched"): 0.921}
TOP_N = 15


def pipe(model):
    """StandardScaler then the regression model."""
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def task3a_correlation(rep, subs):
    """Correlation matrix of the four viewing columns and every pair with |r| > 0.9."""
    rep.h("Task 3 - Collinearity and a spend model")
    rep.h("(a) Correlation of the viewing columns", 3)
    corr = subs[VIEWING].corr()
    rep.table(corr.round(3), index=True)
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(VIEWING) for b in VIEWING[i + 1:]]
    high = sorted([p for p in pairs if abs(p[2]) > 0.9], key=lambda p: -abs(p[2]))
    rep.p("Pairs with |r| > 0.9:")
    rep.table(pd.DataFrame([(a, b, round(r, 3)) for a, b, r in high], columns=["feature 1", "feature 2", "r"]))
    for a, b, r in high:
        rep.check(f"r({a}, {b})", round(r, 3), REF_CORR.get((a, b), float("nan")), tol=0.01)
    rep.check("pairs above 0.9", len(high), 5)
    rep.check("r(sports, channels) (below the line)", round(corr.loc["sports_hours_per_week", "channels_watched"], 3),
              0.891, tol=0.01)


def task3b_models(rep, subs):
    """Fit LinearRegression, Ridge and Lasso pipelines on the stayers; tune alpha by 5-fold CV on train."""
    rep.h("(b) Next-cycle spend model (stayers only)", 3)
    stay = subs[subs["churned"] == 0]
    assert stay[FEATURES + [TARGET]].notna().all().all(), "stayers must have no blanks in the model columns"
    X_train, X_test, y_train, y_test = train_test_split(stay[FEATURES], stay[TARGET], test_size=0.2,
                                                        random_state=SEED)
    rep.check("train rows", len(X_train), 1508)
    rep.check("test rows", len(X_test), 378)

    lr = pipe(LinearRegression()).fit(X_train, y_train)
    lr_cv = GridSearchCV(pipe(LinearRegression()), {}, cv=5, scoring="r2").fit(X_train, y_train)
    ridge = GridSearchCV(pipe(Ridge()), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    lasso = GridSearchCV(pipe(Lasso(max_iter=10000)), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    fitted = {"LinearRegression": (lr, "-", lr_cv.best_score_),
              "Ridge": (ridge.best_estimator_, ridge.best_params_["model__alpha"], ridge.best_score_),
              "Lasso": (lasso.best_estimator_, lasso.best_params_["model__alpha"], lasso.best_score_)}
    rows = []
    for name, (m, alpha, cv_r2) in fitted.items():
        pred = m.predict(X_test)
        rows.append({"model": name, "best alpha": alpha, "CV R2 (train, 5-fold)": round(cv_r2, 4),
                     "test R2": round(r2_score(y_test, pred), 4),
                     "test MAE (INR)": round(mean_absolute_error(y_test, pred), 2),
                     "test RMSE (INR)": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2)})
    res = pd.DataFrame(rows)
    rep.table(res)
    rep.p("Alpha was chosen with GridSearchCV(cv=5, scoring='r2') on the 1,508 training rows only; the 378 test rows "
          "were used once, for the figures above.")
    for r in rows:
        rep.check(f"{r['model']} test R2", r["test R2"], 0.993, tol=TOL)
        rep.check(f"{r['model']} test MAE", r["test MAE (INR)"], 20, tol=3)
        rep.check(f"{r['model']} test RMSE", r["test RMSE (INR)"], 25, tol=3)
    rep.check("Ridge best alpha", fitted["Ridge"][1], 0.01)
    rep.check("Lasso best alpha", fitted["Lasso"][1], 0.1)
    return X_train, y_train, fitted


def task3c_lasso(rep, lasso, X_train, y_train):
    """Report the Lasso coefficients and which are exactly zero."""
    rep.h("(c) Lasso removes features", 3)
    coef = pd.Series(lasso.named_steps["model"].coef_, index=FEATURES)
    rep.table(pd.DataFrame({"feature": FEATURES, "Lasso coefficient (standardised)": coef.round(4).to_numpy()}))
    zero = [f for f in FEATURES if coef[f] == 0.0]
    rep.check("Lasso coefficients exactly zero", ", ".join(zero), "tenure_months, hours_watched_per_week, channels_watched")
    c = X_train.assign(**{TARGET: y_train}).corr()
    r = lambda a, b: f"{c.loc[a, b]:.2f}"
    rep.p(f"Correlations on the training rows: hours_watched_per_week moves with hd_hours_per_week (r = "
          f"{r('hours_watched_per_week', 'hd_hours_per_week')}) and sports_hours_per_week ("
          f"{r('hours_watched_per_week', 'sports_hours_per_week')}), and channels_watched with hd_hours_per_week ("
          f"{r('channels_watched', 'hd_hours_per_week')}), so once HD and sports hours are in the model, total hours "
          f"and channels repeat what is already there. Monthly recharge alone tracks next-cycle spend at r = "
          f"{r('monthly_recharge_inr', TARGET)}, and tenure_months' weaker link with spend (r = "
          f"{r('tenure_months', TARGET)}) is shared with monthly recharge (r = "
          f"{r('tenure_months', 'monthly_recharge_inr')}) and viewing (r = "
          f"{r('tenure_months', 'hours_watched_per_week')}), so it adds nothing of its own. The L1 penalty charges for every unit of coefficient "
          f"whichever correlated feature carries it, so Lasso keeps one member of each redundant group and sets the "
          f"others exactly to zero, because dropping a feature whose information is already present costs almost "
          f"no fit but saves penalty.")


def task3d_stability(rep, X_train, y_train):
    """Std of the hours_watched_per_week coefficient across five 80% subsamples: LinearRegression vs Ridge(30)."""
    rep.h("(d) Coefficient stability", 3)
    j = FEATURES.index("hours_watched_per_week")
    rows = []
    for k in range(5):
        Xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[Xs.index]
        b_lr = pipe(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[j]
        b_rg = pipe(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[j]
        rows.append({"subsample (random_state)": k, "LinearRegression coef": round(b_lr, 3), "Ridge(30) coef": round(b_rg, 3),
                     "_lr": b_lr, "_rg": b_rg})
    df = pd.DataFrame(rows)
    lr, rg = df["_lr"].to_numpy(), df["_rg"].to_numpy()
    rep.table(df.drop(columns=["_lr", "_rg"]))
    sd = pd.DataFrame({"statistic": ["std, ddof=0 (population)", "std, ddof=1 (sample)"],
                       "LinearRegression": [round(np.std(lr, ddof=0), 3), round(np.std(lr, ddof=1), 3)],
                       "Ridge(alpha=30)": [round(np.std(rg, ddof=0), 3), round(np.std(rg, ddof=1), 3)]})
    rep.table(sd)
    assert np.std(rg) < np.std(lr), "Ridge coefficient should vary less than the unregularised one"
    rep.check("std ddof=0 LinearRegression", round(np.std(lr, ddof=0), 3), 1.95, tol=0.2)
    rep.check("std ddof=0 Ridge(30)", round(np.std(rg, ddof=0), 3), 0.90, tol=0.2)
    rep.check("std ddof=1 LinearRegression", round(np.std(lr, ddof=1), 3), 2.17, tol=0.2)
    rep.check("std ddof=1 Ridge(30)", round(np.std(rg, ddof=1), 3), 1.00, tol=0.2)
    rep.check("Ridge std < LinearRegression std", bool(np.std(rg) < np.std(lr)), True)
    rep.p("The reported figure is the population standard deviation (np.std, ddof=0); ddof=1 is shown alongside. "
          "With four viewing columns correlated above 0.9, plain least squares can trade weight between them almost "
          "for free, so the hours_watched_per_week coefficient swings with whichever 80% of rows it sees, even though "
          "the predictions barely change. Ridge's penalty shares the weight across the correlated group and shrinks it, "
          "so the coefficient is about half as variable; individual coefficients of correlated features should "
          "therefore not be read as the effect of that one feature, only the group's combined contribution and the "
          "predictions are trustworthy.")


def task4_revenue_at_risk(rep, subs, ridge):
    """Revenue at risk = churn probability x predicted next recharge for the 480 Part B test subscribers."""
    rep.h("Task 4 - Revenue at risk")
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    segs = pd.read_csv(os.path.join(OUT, "segments.csv"))
    rep.check("test_scores.csv rows", len(scores), 480)
    df = scores.merge(subs[["subscriber_id"] + FEATURES], on="subscriber_id", how="left", validate="one_to_one")
    df = df.merge(segs[["subscriber_id", "segment_name"]], on="subscriber_id", how="left", validate="one_to_one")
    assert df[FEATURES + ["segment_name"]].notna().all().all() and len(df) == 480
    df["predicted_next_recharge_inr"] = ridge.predict(df[FEATURES]).round(2)
    df["revenue_at_risk_inr"] = (df["churn_probability"] * df["predicted_next_recharge_inr"]).round(2)
    top = (df.sort_values(["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]).head(TOP_N)
           [["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
             "segment_name", "churned"]].reset_index(drop=True))
    top["churn_probability"] = top["churn_probability"].round(4)
    top.to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)
    rep.p(f"Next-cycle recharge was predicted for every test subscriber (including those who left) with the tuned "
          f"Ridge pipeline (alpha = {ridge.named_steps['model'].alpha}); revenue_at_risk_inr = churn_probability x "
          f"predicted_next_recharge_inr. The top {TOP_N}, written to `outputs/retention_priority.csv`:")
    rep.table(top)
    n_churned = int(top["churned"].sum())
    assert n_churned >= 9, f"only {n_churned} of the top {TOP_N} churned (bar: at least 9)"
    total = float(top["revenue_at_risk_inr"].sum())
    print(f"top-{TOP_N} total revenue at risk (INR)  got: {total:.2f} | ref: none given (depends on model choice)")
    rep.check(f"top-{TOP_N} who actually churned", n_churned, 12)
    rep.check("retention_priority.csv rows", len(top), TOP_N)
    rep.p(f"These {TOP_N} subscribers hold INR {top['revenue_at_risk_inr'].sum():,.2f} of expected revenue at risk, "
          f"and {n_churned} of them actually churned (base rate 21%). This list is built from test-set subscribers "
          f"whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.")


def main():
    """Run Part C tasks 3-4 and write reports/part_c_spend.md."""
    rep = Report("part_c_spend", "Part C - Spend model and revenue at risk")
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    task3a_correlation(rep, subs)
    X_train, y_train, fitted = task3b_models(rep, subs)
    task3c_lasso(rep, fitted["Lasso"][0], X_train, y_train)
    task3d_stability(rep, X_train, y_train)
    task4_revenue_at_risk(rep, subs, fitted["Ridge"][0])
    rep.write()


if __name__ == "__main__":
    main()
