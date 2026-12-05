"""Part B: churn prediction you can trust (tasks 1-4: framing, split, leakage, preprocessing, baselines).

Run from the repo root (after part_a_clean.py):  python part_b_churn.py
Order of data use: train (fit everything) -> validation (compare models) -> test (touched once, at the very end).
"""
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, LEAKY, NUMERIC, TARGET, build_feature_table, build_preprocessor
from report_utils import Report

CLEAN = os.path.join("data", "clean")
SEED = 42
TOL = 0.03
COST_FN, COST_FP = 1200, 300          # missed churner (lost revenue) / needless retention offer


def load_table():
    """Read the clean Part A tables and build the modelling table."""
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN, "recharges.csv"))
    return build_feature_table(subs, rech)


def split(table):
    """Stratified 60/20/20 split: hold out 20% test first, then 25% of the rest as validation."""
    y = table[TARGET]
    rest, test = train_test_split(table, test_size=0.2, stratify=y, random_state=SEED)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=SEED)
    return train, val, test


def make_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Every model is Pipeline(preprocessor, model) so preprocessing is learned from the fitting rows only."""
    return Pipeline([("prep", build_preprocessor(numeric, categorical)), ("model", model)])


def churn_scores(y_true, y_pred):
    """Accuracy plus precision / recall / F1 of the churn class (1)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}


def task1_framing(rep, table):
    """Task 1: framing table and class balance."""
    rep.h("Task 1 - Framing the problem")
    rep.table(pd.DataFrame([
        ("What decision does the prediction drive?",
         "Whether to make a subscriber a retention offer before the April 2026 cycle."),
        ("Who acts, and what do they do differently?",
         "The retention desk calls flagged subscribers with a retention offer; unflagged subscribers get no outreach."),
        ("Exact target column", f"`{TARGET}` (1 = cancelled in April 2026, 0 = stayed)."),
        ("Number, category or absent?", "A category (binary classification)."),
        ("What does a wrong prediction cost?",
         f"Missed churner (false negative): INR {COST_FN:,} lost revenue. "
         f"Needless offer (false positive): INR {COST_FP:,}. A miss costs 4x a needless offer."),
    ], columns=["question", "answer"]))
    n, k = len(table), int(table[TARGET].sum())
    rep.check("subscribers", n, 2400)
    rep.check("churners", k, 514)
    rep.check("churn rate %", round(100 * k / n, 2), 21.42)


def task2a_features(rep, table):
    """Task 2a: modelling table checks."""
    rep.h("Task 2a - Modelling table")
    rep.p(f"Numeric features ({len(NUMERIC)}): {', '.join(NUMERIC)}.\n\n"
          f"Categorical features ({len(CATEGORICAL)}): {', '.join(CATEGORICAL)}.\n\n"
          "Recharge features are computed from the clean recharges as of 2026-03-31; subscribers with no recharge "
          "rows get 0 for both counts and a missing recency_days (imputed later inside the pipeline).")
    rep.check("numeric features", len(NUMERIC), 12)
    rep.check("categorical features", len(CATEGORICAL), 4)
    rep.check("recency_days missing", int(table["recency_days"].isna().sum()), 76)


def task2b_split(rep, train, val, test):
    """Task 2b: three-way split sizes and churner counts."""
    rep.h("Task 2b - Train / validation / test split")
    rep.table(pd.DataFrame([(name, len(d), int(d[TARGET].sum()), round(d[TARGET].mean(), 4))
                            for name, d in (("train", train), ("validation", val), ("test", test))],
                           columns=["set", "rows", "churners", "churn rate"]))
    for name, d, ref_n, ref_k in (("train", train, 1440, 308), ("validation", val, 480, 103),
                                   ("test", test, 480, 103)):
        rep.check(f"{name} rows", len(d), ref_n)
        rep.check(f"{name} churners", int(d[TARGET].sum()), ref_k)
    rep.p("- **Train** (1,440 rows) is the only data that models, imputers, scalers and encoders are fitted on.\n"
          "- **Validation** (480 rows) is used to compare models, pick hyper-parameters and choose the alert "
          "threshold, without touching the test set.\n"
          "- **Test** (480 rows) is touched exactly once, at the very end, to give an unbiased estimate of the "
          "chosen model with its chosen threshold.")


def task2c_leakage(rep, train, val):
    """Task 2c: random forest with and without the two leaky columns."""
    rep.h("Task 2c - Leakage experiment")
    rep.p("From the data dictionary's *Known when* column, two columns only exist after the prediction date and "
          "must never be features: `closure_request_logged` (logged when the subscriber asks to close) and "
          "`next_cycle_recharge_inr` (the April recharge itself, blank for leavers). In the leaky run, "
          "closure_request_logged is a categorical column and next_cycle_recharge_inr a numeric one whose blanks "
          "stay missing and go through the same median imputer.")
    rows = []
    for label, num, cat in (("with leaky columns", NUMERIC + ["next_cycle_recharge_inr"],
                             CATEGORICAL + ["closure_request_logged"]),
                            ("without leaky columns", NUMERIC, CATEGORICAL)):
        pipe = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=SEED), num, cat)
        pipe.fit(train[num + cat], train[TARGET])
        s = churn_scores(val[TARGET], pipe.predict(val[num + cat]))
        rows.append((label, round(s["accuracy"], 3), round(s["f1"], 3)))
    rep.table(pd.DataFrame(rows, columns=["random forest", "val accuracy", "val churn F1"]))
    (_, acc_l, f1_l), (_, acc_c, f1_c) = rows
    rep.check("leaky val accuracy", acc_l, 0.983, TOL)
    rep.check("leaky val churn F1", f1_l, 0.961, TOL)
    rep.check("clean val accuracy", acc_c, 0.82, TOL)
    rep.check("clean val churn F1", f1_c, 0.51, TOL)
    rep.p("The leaky model scores almost perfectly only because it reads the answer: a closure request and a "
          "blank next-cycle recharge are recorded after (or because) the subscriber decided to leave. On "
          "2026-03-31, when the retention desk must act, neither column exists yet, so the model would have "
          "nothing to read and its real accuracy would collapse to that of the clean model or worse.")


def task3_preprocess(rep, train, full):
    """Task 3: preprocessor fitted on train only; learned statistics and a NaN check."""
    rep.h("Task 3 - Preprocessing without leakage")
    X_cols = NUMERIC + CATEGORICAL
    prep = build_preprocessor().fit(train[X_cols])
    Xt = prep.transform(train[X_cols])
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    num = prep.named_transformers_["num"]
    median_age = float(num.named_steps["impute"].statistics_[NUMERIC.index("age")])
    scaler_tenure = float(num.named_steps["scale"].mean_[NUMERIC.index("tenure_months")])
    full_tenure = float(full["tenure_months"].mean())
    n_out = len(prep.get_feature_names_out())
    assert Xt.shape[1] == n_out
    assert not np.isnan(Xt).any(), "missing values remain after the transform"
    rep.check("output columns", n_out, 31)
    rep.check("learned median age (train)", round(median_age, 2), 38.0, TOL)
    rep.check("scaler mean tenure_months (train)", round(scaler_tenure, 2), 22.65, TOL)
    rep.check("full-data mean tenure_months", round(full_tenure, 2), 22.46, TOL)
    rep.check("missing values after transform", int(np.isnan(Xt).sum()), 0)
    rep.p("The scaler's mean differs from the full-data mean because it was learned from the 1,440 training rows "
          "only; validation and test rows never influence it, which is exactly what keeps the preprocessing free "
          "of leakage.")


def task4_models(rep, train, val):
    """Task 4: majority baseline, logistic regression, unrestricted tree / forest, and a tree-depth sweep."""
    X_cols = NUMERIC + CATEGORICAL
    Xtr, ytr, Xva, yva = train[X_cols], train[TARGET], val[X_cols], val[TARGET]

    rep.h("Task 4 - Baseline, simple models and overfitting (validation set)")
    base = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(Xtr, ytr)
    sb = churn_scores(yva, base.predict(Xva))
    lr = make_pipeline(LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    sl = churn_scores(yva, lr.predict(Xva))
    rep.table(pd.DataFrame([(name, *(round(s[k], 3) for k in ("accuracy", "precision", "recall", "f1")))
                            for name, s in (("majority baseline (always stays)", sb),
                                            ("logistic regression", sl))],
                           columns=["model", "accuracy", "precision", "recall", "F1"]))
    rep.check("baseline val accuracy", round(sb["accuracy"], 3), 0.785, TOL)
    rep.check("baseline val churn F1", round(sb["f1"], 3), 0.0, TOL)
    for k, ref in (("accuracy", 0.833), ("precision", 0.646), ("recall", 0.495), ("f1", 0.560)):
        rep.check(f"logistic regression val {k}", round(sl[k], 3), ref, TOL)

    rep.h("Unrestricted tree and forest", 3)
    rows = []
    for name, model, ref_f1 in (("decision tree", DecisionTreeClassifier(random_state=SEED), 0.46),
                                ("random forest", RandomForestClassifier(n_estimators=100, random_state=SEED), 0.51)):
        pipe = make_pipeline(model).fit(Xtr, ytr)
        tr_acc = accuracy_score(ytr, pipe.predict(Xtr))
        va_f1 = f1_score(yva, pipe.predict(Xva))
        rows.append((name, round(tr_acc, 3), round(va_f1, 3), ref_f1))
    rep.table(pd.DataFrame([r[:3] for r in rows], columns=["model", "train accuracy", "val churn F1"]))
    for name, tr_acc, va_f1, ref_f1 in rows:
        rep.check(f"{name} train accuracy", tr_acc, 1.0, TOL)
        rep.check(f"{name} val churn F1", va_f1, ref_f1, TOL)

    rep.h("Decision tree max_depth sweep", 3)
    sweep = []
    for d in range(1, 11):
        pipe = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=SEED)).fit(Xtr, ytr)
        sweep.append((d, round(accuracy_score(ytr, pipe.predict(Xtr)), 3),
                      round(f1_score(yva, pipe.predict(Xva)), 3)))
    sw = pd.DataFrame(sweep, columns=["max_depth", "train accuracy", "val churn F1"])
    sw["gap (train acc - val F1)"] = (sw["train accuracy"] - sw["val churn F1"]).round(3)
    rep.table(sw)
    best = sw.loc[sw["val churn F1"].idxmax()]
    rep.check("train accuracy at depth 1", float(sw.loc[0, "train accuracy"]), 0.815, TOL)
    rep.check("train accuracy at depth 10", float(sw.loc[9, "train accuracy"]), 0.957, TOL)
    rep.check("best val F1", float(best["val churn F1"]), 0.545, TOL)
    rep.check("best depth within 5-7", bool(5 <= int(best["max_depth"]) <= 7), True)
    rep.check("val F1 at depth 10", float(sw.loc[9, "val churn F1"]), 0.44, TOL)
    rep.p(f"Best validation F1 is at depth {int(best['max_depth'])}. As depth grows, training accuracy keeps "
          "climbing while validation F1 peaks and then falls, so the widening gap shows the tree is memorising "
          "noise in the 1,440 training rows rather than learning patterns that carry over to new subscribers. A "
          "greedy tree overfits because each split is chosen only to purify the current node, with no look-ahead "
          "or penalty, so left unchecked it keeps splitting until tiny leaves fit individual training rows.")


def main():
    """Run Part B tasks 1-4 and write reports/part_b_churn.md."""
    rep = Report("part_b_churn", "Part B - Churn prediction you can trust")
    table = load_table()
    train, val, test = split(table)
    task1_framing(rep, table)
    task2a_features(rep, table)
    task2b_split(rep, train, val, test)
    task2c_leakage(rep, train, val)
    task3_preprocess(rep, train, table)
    task4_models(rep, train, val)
    rep.write()


if __name__ == "__main__":
    main()
