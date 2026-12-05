"""Part B: churn prediction you can trust (tasks 1-7: framing, split, leakage, preprocessing, baselines,
cross-validated tuning, cost-based threshold + single test evaluation, explanation and persistence).

Run from the repo root (after part_a_clean.py):  python part_b_churn.py
Order of data use: train (fit everything) -> validation (compare models) -> test (touched once, at the very end).
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, LEAKY, NUMERIC, TARGET, build_feature_table, build_preprocessor
from report_utils import Report

CLEAN = os.path.join("data", "clean")
OUT = "outputs"
SEED = 42
TOL = 0.03
COST_FN, COST_FP = 1200, 300          # missed churner (lost revenue) / needless retention offer
X_COLS = NUMERIC + CATEGORICAL
THRESHOLDS = np.round(np.arange(0.10, 0.90 + 1e-9, 0.05), 2)   # 0.10 .. 0.90; np.round removes float drift
NAMES = {"lr": "logistic regression", "rf": "random forest"}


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


def cost_of(y_true, y_pred):
    """Business cost of a set of decisions: INR 1,200 per missed churner + INR 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def task5_tune(rep, train):
    """Task 5: GridSearchCV(scoring='f1') with StratifiedKFold(5) on the training rows only."""
    rep.h("Task 5 - Tuning with cross-validation (training rows only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Xtr, ytr = train[X_COLS], train[TARGET]
    grids = {
        "lr": (make_pipeline(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "rf": (make_pipeline(RandomForestClassifier(random_state=SEED)),
               {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
                "model__max_features": [3, 4, 5]}),
    }
    searches, rows = {}, []
    for key, (pipe, grid) in grids.items():
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1).fit(Xtr, ytr)
        searches[key] = gs
        n_comb = len(gs.cv_results_["params"])
        i = gs.best_index_
        best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        rows.append((NAMES[key], n_comb, n_comb * cv.get_n_splits(),
                     ", ".join(f"{k}={v}" for k, v in sorted(best.items())),
                     round(gs.best_score_, 3), round(float(gs.cv_results_["std_test_score"][i]), 3)))
    rep.table(pd.DataFrame(rows, columns=["model", "combinations", "fits (x5 folds)", "best parameters",
                                          "best mean CV F1", "CV F1 std"]))

    lr_res = pd.DataFrame({"C": searches["lr"].cv_results_["param_model__C"].astype(float),
                           "mean CV F1": searches["lr"].cv_results_["mean_test_score"].round(3),
                           "std": searches["lr"].cv_results_["std_test_score"].round(3)})
    rep.h("Logistic regression: every C", 3)
    rep.table(lr_res)

    lr, rf = searches["lr"], searches["rf"]
    lr_std = float(lr.cv_results_["std_test_score"][lr.best_index_])
    rf_std = float(rf.cv_results_["std_test_score"][rf.best_index_])
    rep.h("Checks", 3)
    rep.check("LR combinations", len(lr.cv_results_["params"]), 5)
    rep.check("LR best C", float(lr.best_params_["model__C"]), 100.0)
    rep.check("LR best mean CV F1", round(lr.best_score_, 3), 0.507, TOL)
    rep.check("LR CV F1 std", round(lr_std, 3), 0.035, TOL)
    rep.check("LR: every C >= 0.1 within 0.01 of best",
              bool((lr_res.loc[lr_res["C"] >= 0.1, "mean CV F1"] >= lr.best_score_ - 0.01 - 1e-9).all()), True)
    rep.check("RF combinations", len(rf.cv_results_["params"]), 45)
    rep.check("RF fits", len(rf.cv_results_["params"]) * cv.get_n_splits(), 225)
    rep.check("RF best max_depth", int(rf.best_params_["model__max_depth"]), 8)
    rep.check("RF best max_features", int(rf.best_params_["model__max_features"]), 5)
    rep.check("RF best n_estimators", int(rf.best_params_["model__n_estimators"]), 100)
    rep.check("RF best mean CV F1", round(rf.best_score_, 3), 0.434, TOL)
    rep.check("RF CV F1 std", round(rf_std, 3), 0.060, TOL)

    steady, other = ("logistic regression", "random forest") if lr_std < rf_std else ("random forest", "logistic regression")
    rep.p(f"The **{steady}** is the more consistent model across folds (CV F1 std {min(lr_std, rf_std):.3f} versus "
          f"{max(lr_std, rf_std):.3f} for the {other}). This matters because each fold is a different sample of "
          "subscribers, so a small spread means the score we expect on next month's subscribers is predictable; a "
          "large spread means a single lucky or unlucky split could have made the model look better or worse than "
          "it really is, and a hyper-parameter choice made on such noisy scores is less trustworthy. Note that the "
          "F1 here uses the default 0.5 cut-off; task 6 replaces it with a cost-based threshold.")
    return {k: gs.best_estimator_ for k, gs in searches.items()}


def task6_threshold_and_test(rep, models, val, test):
    """Task 6: choose each model's threshold by cost on VALIDATION, then evaluate once on TEST; select by val cost."""
    rep.h("Task 6 - Cost-based alert threshold (validation), then a single test evaluation")
    yva = val[TARGET].to_numpy()
    curve = pd.DataFrame({"threshold": THRESHOLDS})
    chosen = {}
    for key, pipe in models.items():
        p = pipe.predict_proba(val[X_COLS])[:, 1]
        curve[f"{NAMES[key]} val cost (INR)"] = [cost_of(yva, (p >= t).astype(int)) for t in THRESHOLDS]
        col = curve[f"{NAMES[key]} val cost (INR)"]
        i = int(col.idxmin())                       # first (lowest) threshold among ties
        chosen[key] = (float(curve.loc[i, "threshold"]), int(col[i]))
    rep.p("Cost = 1,200 x missed churners + 300 x needless offers, on the 480 validation subscribers; a subscriber "
          "is flagged when churn probability >= threshold.")
    rep.table(curve)
    for key, ref_t, ref_c in (("rf", 0.30, 51900), ("lr", 0.20, 56400)):
        rep.check(f"{NAMES[key]} cheapest val threshold", chosen[key][0], ref_t, 0.10)
        rep.check(f"{NAMES[key]} val cost at that threshold (INR)", chosen[key][1], ref_c, 5000)

    # ---- only now: each model with its own validation threshold, applied to the test set once
    rep.h("Test set (touched once, thresholds fixed from validation)", 3)
    yte = test[TARGET].to_numpy()
    n_churn = int(yte.sum())
    no_action, offer_all = COST_FN * n_churn, COST_FP * int(len(yte) - n_churn)
    rows, test_res = [], {}
    for key in ("rf", "lr"):
        t = chosen[key][0]
        pred = (models[key].predict_proba(test[X_COLS])[:, 1] >= t).astype(int)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(yte, pred, labels=[0, 1]).ravel())
        s = churn_scores(yte, pred)
        c = cost_of(yte, pred)
        test_res[key] = dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=s["precision"], recall=s["recall"], f1=s["f1"], cost=c)
        rows.append((f"{NAMES[key]} @ {t:.2f}", tn, fp, fn, tp, round(s["precision"], 3), round(s["recall"], 3),
                     round(s["f1"], 3), f"{c:,}", f"{100 * c / no_action:.0f}%"))
    rows.append(("no action (flag nobody)", len(yte) - n_churn, 0, n_churn, 0, "-", 0.0, 0.0, f"{no_action:,}", "100%"))
    rows.append(("offer everybody", 0, len(yte) - n_churn, 0, n_churn, round(n_churn / len(yte), 3), 1.0,
                 round(2 * n_churn / (len(yte) + n_churn), 3), f"{offer_all:,}", f"{100 * offer_all / no_action:.0f}%"))
    rep.table(pd.DataFrame(rows, columns=["policy", "TN", "FP", "FN", "TP", "precision", "recall", "F1",
                                          "cost (INR)", "% of no-action"]))
    rep.check("test churners", n_churn, 103)
    rep.check("no-action cost (INR)", no_action, 123600)
    rep.check("offer-everybody cost (INR)", offer_all, 113100)
    refs = {"rf": dict(tn=311, fp=66, fn=29, tp=74, precision=0.529, recall=0.718, f1=0.609, cost=54600),
            "lr": dict(tn=275, fp=102, fn=17, tp=86, precision=0.457, recall=0.835, f1=0.591, cost=51000)}
    for key, ref in refs.items():
        r = test_res[key]
        for k in ("tn", "fp", "fn", "tp"):
            rep.check(f"{NAMES[key]} test {k.upper()} (+-15%)", r[k], ref[k], round(0.15 * ref[k], 1))
        for k in ("precision", "recall", "f1"):
            rep.check(f"{NAMES[key]} test {k}", round(r[k], 3), ref[k], TOL)
        rep.check(f"{NAMES[key]} test cost (INR)", r["cost"], ref["cost"], 5000)

    # ---- selection by VALIDATION cost only
    sel = min(chosen, key=lambda k: chosen[k][1])
    other = "lr" if sel == "rf" else "rf"
    rep.h("Model selection (by validation cost)", 3)
    rep.p(f"Selected: **{NAMES[sel]}** with threshold **{chosen[sel][0]:.2f}** "
          f"(validation cost INR {chosen[sel][1]:,} versus INR {chosen[other][1]:,} for the {NAMES[other]} at "
          f"{chosen[other][0]:.2f}).")
    if sel == "rf":
        why = ("The random forest is chosen because it had the lower cost on the validation set, which is the only "
               "data we allowed ourselves to compare models on; the test result was not used for this choice. Its "
               "price is explainability: the retention desk cannot read a single formula from 100 trees, so we "
               "explain it with feature importances (task 7) and back that up with the logistic-regression signs, "
               "which point the same way (more support calls and failed recharges raise risk, longer tenure lowers "
               "it). The logistic regression would be easier to defend line by line, but on validation it cost more "
               "and the two curves are close, so we take the cheaper model and keep the linear model as the "
               "plain-language explanation for agents.")
    else:
        why = ("The logistic regression is chosen because it had the lower cost on the validation set, which is the "
               "only data we allowed ourselves to compare models on; the test result was not used for this choice. "
               "It is also the easier model to hand to the retention desk: each coefficient says in which direction "
               "and how strongly a fact such as support calls or tenure moves the risk, so an agent can tell a "
               "subscriber why they were called. The random forest captures interactions the linear model misses, "
               "but it did not repay that complexity in validation cost, so the simpler, explainable model wins.")
    rep.p(why)
    if test_res[other]["cost"] < test_res[sel]["cost"]:
        rep.p(f"On the test set the {NAMES[other]} happens to be cheaper (INR {test_res[other]['cost']:,} versus "
              f"INR {test_res[sel]['cost']:,}). We do not switch: choosing a model because of its test result would "
              "turn the test set into a second validation set, and its estimate would no longer be unbiased. Both "
              "models are well under the 60%-of-no-action bar.")
    print(f"selected model: {NAMES[sel]} | threshold {chosen[sel][0]:.2f} | val cost INR {chosen[sel][1]:,}")
    r = test_res[sel]
    limit = round(0.60 * no_action)
    rep.check("selected test cost <= 60% of no-action (INR)", bool(r["cost"] <= limit), True)
    rep.check("selected test recall >= 0.55", bool(r["recall"] >= 0.55), True)
    rep.check("selected test F1 >= 0.50", bool(r["f1"] >= 0.50), True)
    assert limit == 74160 and r["cost"] <= limit, f"selected test cost {r['cost']} exceeds {limit}"
    assert r["recall"] >= 0.55, f"selected recall {r['recall']:.3f} < 0.55"
    assert r["f1"] >= 0.50, f"selected F1 {r['f1']:.3f} < 0.50"
    return sel, chosen[sel][0]


def task7_explain_persist(rep, models, sel, threshold, test):
    """Task 7: importances and coefficient signs, joblib round-trip, test_scores.csv, leakage statement."""
    rep.h("Task 7 - Explain, persist and score")

    rep.h("(a) Random forest: top 5 feature importances", 3)
    rf = models["rf"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
    readings = {
        "num__support_calls_90d": "Repeated calls to support are the clearest sign of a frustrated subscriber about to leave.",
        "num__recency_days": "The longer since the last successful recharge, the more the subscriber has already drifted away.",
        "num__tenure_months": "New subscribers have not built a habit yet; long-tenured ones rarely leave.",
        "num__n_failed_6m": "Failed recharges interrupt service and push subscribers to cancel.",
        "num__hours_watched_per_week": "Heavy viewers get more value from the service and stay.",
        "num__hd_hours_per_week": "HD viewing tracks overall engagement, so more of it means lower risk.",
        "num__sports_hours_per_week": "Sports viewing tracks overall engagement, so more of it means lower risk.",
        "num__channels_watched": "Watching more channels means more engagement and lower risk.",
        "num__age": "Age adds a small demographic signal.",
        "num__monthly_recharge_inr": "The bill size shifts the perceived value for money.",
        "num__n_success_6m": "More successful recharges mean a steadier paying relationship.",
        "cat__auto_renew_No": "Without auto-renew every cycle is a fresh decision to leave.",
        "cat__auto_renew_Yes": "Auto-renew removes the monthly decision point, so it protects against churn.",
    }
    top = imp.head(5)
    rep.table(pd.DataFrame([(n, round(float(v), 3), readings.get(n, "")) for n, v in top.items()],
                           columns=["feature (get_feature_names_out)", "importance", "business reading"]))
    rep.check("RF top feature", top.index[0], "num__support_calls_90d")
    rep.check("RF importance support_calls_90d", round(float(imp["num__support_calls_90d"]), 3), 0.20, TOL)
    rep.check("RF importance recency_days", round(float(imp["num__recency_days"]), 3), 0.09, TOL)
    rep.check("RF importance tenure_months", round(float(imp["num__tenure_months"]), 3), 0.08, TOL)

    rep.h("(a) Logistic regression: coefficient signs (standardised numerics)", 3)
    lr = models["lr"]
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
    show = ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days",
            "num__hours_watched_per_week", "cat__auto_renew_No"]
    rep.table(pd.DataFrame([(n, round(float(coef[n]), 3), "+ (raises risk)" if coef[n] > 0 else "- (lowers risk)",
                             readings.get(n, "")) for n in show],
                           columns=["feature", "coefficient", "sign", "business reading"]))
    rep.check("LR coef support_calls_90d", round(float(coef["num__support_calls_90d"]), 2), 1.07, 0.10)
    rep.check("LR coef tenure_months", round(float(coef["num__tenure_months"]), 2), -0.51, 0.10)
    rep.check("LR coef n_failed_6m", round(float(coef["num__n_failed_6m"]), 2), 0.21, 0.10)
    rep.check("LR signs (+, -, +)", (bool(coef["num__support_calls_90d"] > 0), bool(coef["num__tenure_months"] < 0),
                                     bool(coef["num__n_failed_6m"] > 0)), (True, True, True))

    rep.h("(b) Saved model", 3)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "churn_model.joblib")
    pipe = models[sel]
    joblib.dump(pipe, path)
    reloaded = joblib.load(path)
    p0 = pipe.predict_proba(test[X_COLS])[:, 1]
    p1 = reloaded.predict_proba(test[X_COLS])[:, 1]
    same = bool(np.array_equal(p0, p1) and np.array_equal(p0 >= threshold, p1 >= threshold))
    assert same, "reloaded model does not reproduce the test predictions"
    rep.table(pd.DataFrame([("file", "outputs/churn_model.joblib"), ("selected model", NAMES[sel]),
                            ("alert threshold (chosen on validation)", f"{threshold:.2f}"),
                            ("flag rule", f"churn_probability >= {threshold:.2f}")], columns=["item", "value"]))
    rep.check("reloaded model reproduces test probabilities and flags exactly", same, True)

    rep.h("(c) Test scores", 3)
    scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].to_numpy(), "churn_probability": p0,
                           "churned": test[TARGET].astype(int).to_numpy()})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    rep.p(f"Wrote `outputs/test_scores.csv` (probabilities from the selected {NAMES[sel]}).")
    rep.check("test_scores.csv rows", len(scores), 480)
    rep.check("test_scores.csv columns", ",".join(scores.columns), "subscriber_id,churn_probability,churned")

    rep.h("(d) No test leakage", 3)
    rep.p("No imputer, scaler, encoder or threshold search saw test rows. Every model is a single Pipeline "
          "(imputers, scaler and one-hot encoder, then the classifier), so preprocessing is re-learned inside each "
          "cross-validation fold and on the training rows only; the alert threshold was chosen on the validation "
          "set; the test set was scored once, at the end, with everything already fixed. The order of use was:\n\n"
          "1. **Train (1,440 rows)**: fit every pipeline; 5-fold stratified cross-validation and GridSearchCV for "
          "hyper-parameters; refit the best pipelines on all training rows.\n"
          "2. **Validation (480 rows)**: leakage experiment, baselines and the tree-depth sweep; predict_proba of "
          "the tuned models, the cost curve over thresholds 0.10-0.90, the cheapest threshold per model and the "
          "choice of the final model by validation cost.\n"
          "3. **Test (480 rows)**: one evaluation of each tuned model at its validation threshold (confusion counts, "
          "precision, recall, F1, cost), the joblib reload check and `outputs/test_scores.csv`.")


def main():
    """Run Part B tasks 1-7 and write reports/part_b_churn.md."""
    rep = Report("part_b_churn", "Part B - Churn prediction you can trust")
    table = load_table()
    train, val, test = split(table)
    task1_framing(rep, table)
    task2a_features(rep, table)
    task2b_split(rep, train, val, test)
    task2c_leakage(rep, train, val)
    task3_preprocess(rep, train, table)
    task4_models(rep, train, val)
    models = task5_tune(rep, train)
    sel, threshold = task6_threshold_and_test(rep, models, val, test)
    task7_explain_persist(rep, models, sel, threshold, test)
    rep.write()


if __name__ == "__main__":
    main()
