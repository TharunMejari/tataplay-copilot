"""Part A, task 5: store the clean tables in SQLite and run the four queries in sql/queries.sql.

Run from the repo root (after part_a_clean.py):  python part_a_sql.py
"""
import os
import re
import sqlite3

import pandas as pd

from report_utils import Report

CLEAN, DB, SQL = os.path.join("data", "clean"), os.path.join("data", "tataplay.db"), os.path.join("sql", "queries.sql")


def load_clean():
    """Read the three clean CSVs; recharge_date stays an ISO 'YYYY-MM-DD' string, SQLite's standard date form."""
    return {t: pd.read_csv(os.path.join(CLEAN, f"{t}.csv")) for t in ("subscribers", "recharges", "plans")}


def write_db(tables):
    """Write each clean table to data/tataplay.db, replacing any previous version."""
    with sqlite3.connect(DB) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)


def read_queries(path=SQL):
    """Split sql/queries.sql on its `-- Qn` marker lines; return {'Q1': sql, ...} in file order."""
    with open(path, encoding="utf-8") as f:
        parts = re.split(r"^-- (Q\d+)\b.*$", f.read(), flags=re.M)
    queries = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2])}
    assert list(queries) == ["Q1", "Q2", "Q3", "Q4"], list(queries)
    return queries


def main():
    """Build the database, run Q1-Q4, check them against the references and write reports/part_a_sql.md."""
    rep = Report("part_a_sql", "Part A - SQLite database and queries")
    print("sqlite3.sqlite_version:", sqlite3.sqlite_version)
    assert tuple(map(int, sqlite3.sqlite_version.split("."))) >= (3, 25), "window functions need SQLite 3.25+"
    rep.p(f"SQLite version {sqlite3.sqlite_version} (window functions need 3.25 or newer).")

    tables = load_clean()
    write_db(tables)
    queries = read_queries()
    with sqlite3.connect(DB) as con:
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        res = {k: pd.read_sql_query(q, con) for k, q in queries.items()}
    rep.p("data/tataplay.db tables: " + ", ".join(f"{t} ({n} rows)" for t, n in counts.items())
          + ". Every query uses only recharges with status = 'success'.")

    # ---- Q1
    rep.h("Q1 - Revenue by plan")
    q1 = res["Q1"]
    rep.table(q1)
    ref1 = [("Premium", 1471199, 860.35, 339), ("Standard", 1323622, 492.60, 559),
            ("Standard HD", 1283471, 645.61, 407), ("Premium Plus", 1262398, 1075.30, 228),
            ("Basic", 782554, 326.61, 493), ("Basic Lite", 334329, 224.83, 298)]
    rep.check("Q1 plan order by revenue", " > ".join(q1["plan_name"]), " > ".join(r[0] for r in ref1))
    q1i = q1.set_index("plan_name")
    for plan, rev, avg, n in ref1:
        rep.check(f"Q1 {plan} revenue", int(q1i.at[plan, "revenue_inr"]), rev)
        rep.check(f"Q1 {plan} avg amount", round(float(q1i.at[plan, "avg_amount_inr"]), 2), avg)
        rep.check(f"Q1 {plan} distinct subscribers", int(q1i.at[plan, "subscribers"]), n)

    m = (tables["recharges"].query("status == 'success'")
         .merge(tables["subscribers"], on="subscriber_id").merge(tables["plans"], on="plan_id"))
    g = m.groupby("plan_name").agg(revenue_inr=("amount_inr", "sum"), avg_amount_inr=("amount_inr", "mean"),
                                   subscribers=("subscriber_id", "nunique")).loc["Premium"]
    rep.p("Pandas cross-check of one row (merge the clean CSVs, then groupby plan_name):")
    rep.check("pandas Premium revenue = SQL", int(g["revenue_inr"]), int(q1i.at["Premium", "revenue_inr"]))
    rep.check("pandas Premium avg = SQL", round(float(g["avg_amount_inr"]), 2), float(q1i.at["Premium", "avg_amount_inr"]))
    rep.check("pandas Premium subscribers = SQL", int(g["subscribers"]), int(q1i.at["Premium", "subscribers"]))

    # ---- Q2
    rep.h("Q2 - Subscribers who never successfully recharged")
    q2 = res["Q2"]
    rep.check("Q2 subscribers with no successful recharge", len(q2), 76)
    rep.check("Q2 of whom tenure_months = 0", int((q2["tenure_months"] == 0).sum()), 68)
    rep.p("Tenure of these subscribers: " + ", ".join(f"{t} months: {n}" for t, n in
                                                      q2["tenure_months"].value_counts().sort_index().items()) + ".")
    rep.p("An INNER JOIN keeps only subscribers who have at least one matching successful recharge, so these 76 "
          "subscribers would simply not appear in the result, with no error or warning. Any count or average built "
          "on that join would describe only paying subscribers and silently drop the newest and most at-risk "
          "accounts, which is why the LEFT JOIN with an IS NULL filter is needed to find them.")

    # ---- Q3
    rep.h("Q3 - Ranking within a city")
    q3 = res["Q3"]
    r1 = q3[q3["rnk"] == 1].groupby("city").size()
    rn1 = q3[q3["row_num"] == 1].groupby("city").size()
    tbl = pd.DataFrame({"city": r1.index, "RANK() = 1": r1.values, "DENSE_RANK() = 1":
                        q3[q3["dense_rnk"] == 1].groupby("city").size().reindex(r1.index).values,
                        "ROW_NUMBER() = 1": rn1.reindex(r1.index).values})
    rep.table(tbl)
    for city, ref in [("Bengaluru", 10), ("Chennai", 10), ("Delhi", 5), ("Hyderabad", 5),
                      ("Kolkata", 2), ("Mumbai", 6), ("Pune", 4)]:
        rep.check(f"Q3 {city} subscribers with RANK() = 1", int(r1.get(city, 0)), ref)
    rep.check("Q3 ROW_NUMBER() = 1 is exactly 1 in every city", bool((rn1 == 1).all() and len(rn1) == 7), True)
    kol = q3[q3["city"] == "Kolkata"].head(4)[["subscriber_id", "total", "rnk", "dense_rnk", "row_num"]]
    rep.p("Kolkata, first four rows:")
    rep.table(kol)
    ref_kol = [("TP00074", 6876, 1, 1, 1), ("TP00917", 6876, 1, 1, 2), ("TP00143", 6582, 3, 2, 3), ("TP01355", 6582, 3, 2, 4)]
    for got, ref in zip(kol.itertuples(index=False, name=None), ref_kol):
        rep.check(f"Q3 Kolkata row {ref[0]}", tuple(int(x) if not isinstance(x, str) else x for x in got), ref)
    rep.p("For \"the top spender per city\" RANK() is the right choice, because it keeps every tied top spender and "
          "its numbers match real positions; ROW_NUMBER() arbitrarily drops tied subscribers (in Kolkata TP00917, "
          "who spent the same INR 6,876 as TP00074, gets row number 2 and is left out), and DENSE_RANK() returns the "
          "same rank-1 set but stops matching real positions after a tie (TP00143 shows as 2nd although two people "
          "spent more), so any top-N list built on it is wrong.")

    # ---- Q4
    rep.h("Q4 - Running total for TP00010")
    q4 = res["Q4"]
    rep.table(q4)
    rep.check("Q4 rows", len(q4), 5)
    rep.check("Q4 final running total", int(q4["running_total"].iloc[-1]), 2490)

    rep.h("Queries (sql/queries.sql)")
    for k, q in queries.items():
        rep.p(f"{k}:\n\n```sql\n{q}\n```")
    rep.write()


if __name__ == "__main__":
    main()
