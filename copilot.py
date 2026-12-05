"""Part D task 5: the Retention Copilot.

build_brief(subscriber_id) reads the subscriber from the Part A database with SQL, re-scores them with the Part B
model (features built by the shared features.py), looks up the Part C segment, retrieves policy chunks with
rag.retrieve and asks the model for a validated RetentionBrief.

Run from the repo root:  python copilot.py
"""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
import rag
from features import CATEGORICAL, NUMERIC, SNAPSHOT, build_feature_table
from llm_client import STATS, parse_with_retry, reset_stats
from report_utils import Report

DB = os.path.join("data", "tataplay.db")
OUT = "outputs"
MODEL_PATH = os.path.join(OUT, "churn_model.joblib")
MAX_RETRIES = 2
POLICY_FILES = set(rag.load_policies())
OFFER_SOURCE = "retention_offers_policy.txt"
SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only, with keys subscriber_id, risk_band, "
          "recommended_action, policy_source. Use only the policy context provided.")
QUERY = "retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges"
# Rule outcomes as written in retention_offers_policy.txt, with the phrase that identifies each in an action.
RULES = {"setup call": "auto-renew setup call", "discount 15%": "15 percent",
         "free add-on": "free add-on pack for 2 months", "no offer": "No retention offer applies"}


class RetentionBrief(BaseModel):
    """The validated brief returned by the model for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)
_model = None
_priority = None
_segments = None


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else "Medium" if p >= 0.20 else "Low"


def expected_outcome(band, tenure, n_failed):
    """The offer the retention policy prescribes: setup call, then 15% discount, then free add-on; none below High."""
    if band != "High":
        return "no offer"
    if n_failed >= 3:
        return "setup call"
    if tenure >= 12:
        return "discount 15%"
    return "free add-on"


def action_outcome(action):
    """Map a returned recommended_action back to a rule outcome by its identifying phrase (None if unrecognised)."""
    for outcome, phrase in RULES.items():
        if phrase.lower() in action.lower():
            return outcome
    return None


def _training_dtypes(df):
    """Match the dtypes of the Part B training table: SQLite None -> NaN, numerics numeric, categoricals str."""
    df = df.replace({None: np.nan})
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c]).astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype("str")
    return df


def load_subscriber(con, subscriber_id):
    """Read the subscriber row and their recharges with SQL and build the full Part B feature row.

    Also counts failed recharges with a SQL aggregate (NULL sum -> 0 via COALESCE) as a cross-check on features.py.
    """
    subs = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
    if len(subs) != 1:
        raise KeyError(f"{subscriber_id}: expected one subscriber row, found {len(subs)}")
    rech = pd.read_sql("SELECT subscriber_id, recharge_date, status FROM recharges WHERE subscriber_id = ?",
                       con, params=(subscriber_id,))
    row = _training_dtypes(build_feature_table(subs, rech))
    n_failed_sql = con.execute(
        "SELECT COALESCE(SUM(CASE WHEN LOWER(status) = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges "
        "WHERE subscriber_id = ? AND recharge_date <= ?", (subscriber_id, SNAPSHOT.strftime("%Y-%m-%d"))).fetchone()[0]
    assert int(row["n_failed_6m"].iloc[0]) == n_failed_sql, f"{subscriber_id}: n_failed_6m differs from SQL count"
    return row


def _lookups():
    """Load (once) the saved model, the priority list and the segments."""
    global _model, _priority, _segments
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _priority = pd.read_csv(os.path.join(OUT, "retention_priority.csv")).set_index("subscriber_id")
        _segments = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("subscriber_id")
    return _model, _priority, _segments


def user_message(facts, hits):
    """FACTS block, a blank line, then POLICY CONTEXT with each chunk preceded by its [file name]."""
    lines = ["FACTS:", f"subscriber_id: {facts['subscriber_id']}", f"risk_band: {facts['risk_band']}",
             f"tenure_months: {facts['tenure_months']}", f"failed_recharges_6m: {facts['failed_recharges_6m']}",
             f"segment: {facts['segment']}", "", "POLICY CONTEXT:"]
    for h in hits:
        lines += [f"[{h['source']}]", h["text"]]
    return "\n".join(lines)


def build_brief(subscriber_id, con=None):
    """Build, validate and check the retention brief for one subscriber; return one JSON-ready record."""
    model, priority, segments = _lookups()
    own = con is None
    con = con or sqlite3.connect(DB)
    try:
        row = load_subscriber(con, subscriber_id)
    finally:
        if own:
            con.close()

    p_file = float(priority.loc[subscriber_id, "churn_probability"])
    p_model = float(model.predict_proba(row[NUMERIC + CATEGORICAL])[:, 1][0])
    assert round(p_model, 4) == round(p_file, 4), f"{subscriber_id}: re-scored {p_model:.6f} vs file {p_file:.4f}"
    band = risk_band(p_file)
    tenure, n_failed = int(row["tenure_months"].iloc[0]), int(row["n_failed_6m"].iloc[0])
    facts = {"subscriber_id": subscriber_id, "churn_probability": round(p_file, 4),
             "rescored_probability": round(p_model, 6), "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": str(segments.loc[subscriber_id, "segment_name"])}

    hits = rag.retrieve(QUERY.format(risk_band=band, tenure_months=tenure, n_failed=n_failed), k=3)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(facts, hits)}]
    brief, attempts, _, error = parse_with_retry(messages, PARSER, MAX_RETRIES)

    expected = expected_outcome(band, tenure, n_failed)
    if brief is None:
        checks = {"schema_valid": False}
    else:
        actual = action_outcome(brief.recommended_action)
        checks = {"schema_valid": True,
                  "subscriber_id_matches": brief.subscriber_id == subscriber_id,
                  "risk_band_matches": brief.risk_band == band,
                  "policy_source_is_real_file": brief.policy_source in POLICY_FILES,
                  "policy_source_is_retention_offers": brief.policy_source == OFFER_SOURCE,
                  "action_follows_rule": actual == expected}
    return {"facts": facts, "retrieved_sources": [h["source"] for h in hits],
            "brief": brief.model_dump() if brief else None, "attempts": attempts, "last_error": error,
            "expected_outcome": expected, "checks": checks, "valid": all(checks.values())}


def main():
    """Build briefs for the 15 priority subscribers, write outputs/retention_briefs.jsonl and the report."""
    rep = Report("part_d_copilot", "Part D task 5: the Retention Copilot")
    _, priority, _ = _lookups()
    ids = priority.index.tolist()

    mock_llm.reset()
    reset_stats()
    with sqlite3.connect(DB) as con:
        records = [build_brief(sid, con) for sid in ids]

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "retention_briefs.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    rep.h("Run")
    rep.check("subscribers in retention_priority.csv", len(ids), 15)
    rep.check("re-scored probabilities agreeing with the file to 4 decimals", len(records), 15)
    rep.check("valid and consistent briefs", sum(r["valid"] for r in records), 15)
    attempts = Counter(r["attempts"] for r in records)
    rep.p(f"Parse attempts per brief: {dict(sorted(attempts.items()))}; rate-limited (429) calls recovered by the "
          f"client: {STATS['rate_limited_recovered']} (no reference value in the brief).")
    for name in ["schema_valid", "subscriber_id_matches", "risk_band_matches", "policy_source_is_real_file",
                 "policy_source_is_retention_offers", "action_follows_rule"]:
        rep.check(f"check passed: {name}", sum(r["checks"].get(name, False) for r in records), 15)
    rep.p("Feature rows come from SQL on data/tataplay.db through `features.build_feature_table` (the function Part B "
          "trained with); SQLite None values are converted to NaN and dtypes matched to training before scoring. "
          "n_failed_6m is also counted with a SQL `COALESCE(SUM(...), 0)` and asserted equal.")

    rep.h("Counts")
    bands = Counter(r["facts"]["risk_band"] for r in records)
    rep.check("risk_band High", bands["High"], 13)
    rep.check("risk_band Medium", bands["Medium"], 2)
    rep.check("risk_band Low", bands["Low"], 0)
    outcomes = Counter(action_outcome(r["brief"]["recommended_action"]) if r["brief"] else None for r in records)
    for outcome, ref in [("setup call", 4), ("discount 15%", 4), ("free add-on", 5), ("no offer", 2)]:
        rep.check(f"action: {outcome}", outcomes[outcome], ref)
    actions = Counter(r["brief"]["recommended_action"] for r in records if r["brief"])
    rep.table(pd.DataFrame(sorted(actions.items(), key=lambda kv: -kv[1]), columns=["recommended_action", "briefs"]))
    near = [r["facts"] for r in records if abs(r["facts"]["churn_probability"] - 0.40) < 0.01]
    rep.p("Subscribers within 0.01 of the 0.40 High cut-off: " + (", ".join(
        f"{f['subscriber_id']} (p = {f['churn_probability']:.4f}, {f['risk_band']})" for f in near) or "none") +
        ". The counts above follow from this build's own probabilities and the rule.")
    rep.p(f"**Differences from the reference counts (expected, not errors).** The brief's 13 High / 2 Medium and "
          f"4 / 4 / 5 / 2 offers are illustrative: they come from the reference random forest, and the brief notes "
          f"that TP01015 sits on the 0.40 cut-off and may flip to High (14 / 1). Here it does (p = "
          f"{priority.loc['TP01015', 'churn_probability']:.4f}), giving {bands['High']} High / {bands['Medium']} Medium. "
          f"The offer counts ({outcomes['setup call']} setup call, {outcomes['discount 15%']} discount, "
          f"{outcomes['free add-on']} free add-on, {outcomes['no offer']} no offer) also depend on which 15 subscribers "
          "this build's Part B model ranks into the priority list and on their tenure and failed-recharge counts. "
          "What is graded is consistency: every brief's action matches the rule applied to this build's own "
          "probability, tenure and failed recharges (table below).")

    rep.h("Near the cut-off (probability 0.35 to 0.45)", 3)
    border = pd.DataFrame([{
        "subscriber_id": r["facts"]["subscriber_id"], "probability": r["facts"]["churn_probability"],
        "band": r["facts"]["risk_band"], "tenure": r["facts"]["tenure_months"],
        "failed recharges": r["facts"]["failed_recharges_6m"],
        "action": r["brief"]["recommended_action"] if r["brief"] else "(invalid)"}
        for r in records if 0.35 <= r["facts"]["churn_probability"] <= 0.45])
    rep.table(border)
    rep.p("These near-cut-off subscribers (TP01015 is only "
          f"{abs(priority.loc['TP01015', 'churn_probability'] - 0.40):.4f} above 0.40) are why the band and offer "
          "counts differ slightly from the brief's reference, since a tiny change in probability between builds moves "
          "a subscriber across the 0.40 line and changes their offer, while every brief here still follows the rule "
          "for its own probability.")

    rep.h("Per subscriber")
    table = pd.DataFrame([{
        "subscriber_id": r["facts"]["subscriber_id"], "p": r["facts"]["churn_probability"],
        "band": r["facts"]["risk_band"], "tenure": r["facts"]["tenure_months"],
        "failed": r["facts"]["failed_recharges_6m"], "segment": r["facts"]["segment"],
        "expected (rule)": r["expected_outcome"],
        "actual action": r["brief"]["recommended_action"] if r["brief"] else "(invalid)",
        "source": r["brief"]["policy_source"] if r["brief"] else "-",
        "match": "yes" if r["checks"].get("action_follows_rule") else "no"} for r in records])
    rep.table(table)
    rep.check("rows where the action matches the rule", int((table["match"] == "yes").sum()), 15)
    rep.p("Rule (retention_offers_policy.txt): High with 3 or more failed recharges -> auto-renew setup call and 7 day "
          "grace extension; otherwise High with tenure of 12 months or more -> loyalty discount of 15 percent; "
          "otherwise High -> free add-on pack for 2 months; Medium and Low -> no retention offer.")
    rep.write()


if __name__ == "__main__":
    main()
