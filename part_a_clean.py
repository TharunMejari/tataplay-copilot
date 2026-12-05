"""Part A, tasks 2-4: audit the raw exports, clean subscribers and recharges, write data/clean/*.csv.

Run from the repo root:  python part_a_clean.py
No missing value is filled here: imputation belongs inside the Part B pipeline, after the split.
"""
import os
import shutil

import pandas as pd

from report_utils import Report

RAW, CLEAN = os.path.join("data", "raw"), os.path.join("data", "clean")
CITY_ALIAS = {"bangalore": "bengaluru", "bombay": "mumbai", "madras": "chennai",
              "calcutta": "kolkata", "new delhi": "delhi", "hyd": "hyderabad"}
AUTO_RENEW = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
SEVEN_CITIES = {"Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"}
PLAIN_NUMBER = r"\d+(\.\d+)?"


def read_raw_strings(name):
    """Read a raw CSV with every value as an untouched string; blanks stay as '' (nothing parsed or trimmed)."""
    return pd.read_csv(os.path.join(RAW, name), dtype=str, keep_default_na=False)


def read_raw_typed(name):
    """Read a raw CSV with pandas' default type inference; blanks become missing (NaN), nothing is filled."""
    return pd.read_csv(os.path.join(RAW, name))


def structure_table(df):
    """One row per column: dtype, missing count and missing percentage."""
    miss = df.isna().sum()
    return pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes],
                         "missing": miss.values, "missing_%": (miss / len(df) * 100).round(2).values})


def audit(rep):
    """Task 2: shape, dtypes, missing values and the reference audit figures for the two raw tables."""
    rep.h("Task 2 - Audit of the raw tables")
    subs_t, rech_t = read_raw_typed("subscribers.csv"), read_raw_typed("recharges.csv")
    subs_s, rech_s = read_raw_strings("subscribers.csv"), read_raw_strings("recharges.csv")

    for name, df in [("subscribers.csv", subs_t), ("recharges.csv", rech_t)]:
        rep.h(f"{name}: shape {df.shape[0]} rows x {df.shape[1]} columns", 3)
        rep.table(structure_table(df))

    rep.h("Audit figures - subscribers.csv", 3)
    age_num = pd.to_numeric(subs_s["age"].replace("", None), errors="coerce")
    rep.check("subscribers rows", len(subs_s), 2415)
    rep.check("subscribers exact duplicate rows", int(subs_s.duplicated().sum()), 15)
    rep.check("distinct subscriber_id", subs_s["subscriber_id"].nunique(), 2400)
    rep.check("blank age", int((subs_s["age"] == "").sum()), 99)
    rep.check("age values outside 10-100", int(((age_num < 10) | (age_num > 100)).sum()), 6)
    rep.check("blank payment_mode", int((subs_s["payment_mode"] == "").sum()), 116)
    rep.check("distinct raw city spellings", subs_s["city"].nunique(), 22)
    rep.check("distinct raw auto_renew spellings", subs_s["auto_renew"].nunique(), 6)
    rep.check("blank next_cycle_recharge_inr", int((subs_s["next_cycle_recharge_inr"] == "").sum()), 516)

    rep.h("Audit figures - recharges.csv", 3)
    not_plain = ~rech_s["amount_inr"].str.fullmatch(PLAIN_NUMBER)
    rep.check("recharges rows", len(rech_s), 13055)
    rep.check("recharges exact duplicate rows", int(rech_s.duplicated().sum()), 60)
    rep.check("distinct recharge_id", rech_s["recharge_id"].nunique(), 12995)
    rep.check("amount_inr values that are not plain numbers", int(not_plain.sum()), 366)
    rep.check("distinct raw status spellings", rech_s["status"].nunique(), 6)
    orphans = ~rech_s["subscriber_id"].isin(set(subs_s["subscriber_id"]))
    rep.check("rows whose subscriber_id is not in subscribers.csv", int(orphans.sum()), 10)

    rep.p("Raw spellings found - city: " + ", ".join(repr(c) for c in sorted(subs_s["city"].unique()))
          + "; auto_renew: " + ", ".join(sorted(subs_s["auto_renew"].unique()))
          + "; status: " + ", ".join(sorted(rech_s["status"].unique()))
          + ". Non-numeric amounts all have the form `INR <number>`.")


def clean_subscribers(rep, log):
    """Task 3: deduplicate, standardise city and auto_renew, blank out impossible ages. Nothing is filled."""
    rep.h("Task 3 - Clean subscribers")
    raw = read_raw_typed("subscribers.csv")
    subs = raw.drop_duplicates().reset_index(drop=True)
    log.append(("subscribers", "drop exact duplicate rows", "rows removed", len(raw) - len(subs)))

    key = subs["city"].str.strip().str.lower()
    city = key.replace(CITY_ALIAS).str.title()
    log.append(("subscribers", "city: trim, ignore case, map aliases (Bangalore, Bombay, Madras, Calcutta, "
                "New Delhi, Hyd), title-case", "values changed", int((city != subs["city"]).sum())))
    subs["city"] = city
    assert set(subs["city"]) == SEVEN_CITIES, set(subs["city"])

    ar = subs["auto_renew"].str.strip().str.lower().map(AUTO_RENEW)
    assert ar.notna().all()
    log.append(("subscribers", "auto_renew: map Y / yes / N / no to Yes / No", "values changed",
                int((ar != subs["auto_renew"]).sum())))
    subs["auto_renew"] = ar

    bad_age = subs["age"].notna() & ((subs["age"] < 10) | (subs["age"] > 100))
    log.append(("subscribers", "age outside 10-100 set to missing", "values changed", int(bad_age.sum())))
    subs["age"] = subs["age"].mask(bad_age).astype("Int64")

    rep.check("rows after removing duplicates", len(subs), 2400)
    counts = subs["city"].value_counts()
    for c, ref in [("Mumbai", 524), ("Delhi", 436), ("Chennai", 391), ("Bengaluru", 386),
                   ("Hyderabad", 262), ("Pune", 245), ("Kolkata", 156)]:
        rep.check(f"city {c}", int(counts.get(c, 0)), ref)
    ar_counts = subs["auto_renew"].value_counts()
    rep.check("auto_renew No", int(ar_counts["No"]), 1355)
    rep.check("auto_renew Yes", int(ar_counts["Yes"]), 1045)
    rep.check("missing age", int(subs["age"].isna().sum()), 104)
    rep.check("missing payment_mode", int(subs["payment_mode"].isna().sum()), 114)
    rep.check("churned subscribers", int(subs["churned"].sum()), 514)
    rep.check("churn rate %", round(subs["churned"].mean() * 100, 2), 21.42)
    return subs


def clean_recharges(rep, log, subs):
    """Task 4: deduplicate, drop orphans, lower-case status, repair amounts, parse dates."""
    rep.h("Task 4 - Clean recharges")
    raw = read_raw_typed("recharges.csv")
    rech = raw.drop_duplicates()
    log.append(("recharges", "drop exact duplicate rows", "rows removed", len(raw) - len(rech)))
    n = len(rech)
    rech = rech[rech["subscriber_id"].isin(set(subs["subscriber_id"]))].reset_index(drop=True)
    log.append(("recharges", "drop rows whose subscriber_id is not a known subscriber", "rows removed", n - len(rech)))

    status = rech["status"].str.lower()
    log.append(("recharges", "status lower-cased", "values changed", int((status != rech["status"]).sum())))
    rech["status"] = status

    amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad = amount.isna()
    monthly = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    amount = amount.where(~bad, monthly)
    assert amount.notna().all()
    log.append(("recharges", "amount_inr converted to a number; text values (e.g. 'INR 498') rebuilt as the "
                "subscriber's monthly_recharge_inr", "values rebuilt", int(bad.sum())))
    rech["amount_inr"] = amount.astype("int64") if (amount % 1 == 0).all() else amount

    dates = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d", errors="coerce")
    assert dates.notna().all()
    log.append(("recharges", "recharge_date parsed as a date (format YYYY-MM-DD)", "values that failed to parse", 0))
    rech["recharge_date"] = dates

    rep.check("rows after duplicates and orphans removed", len(rech), 12985)
    rep.check("amounts rebuilt", int(bad.sum()), 364)
    sc = rech["status"].value_counts()
    rep.check("status success", int(sc["success"]), 11442)
    rep.check("status failed", int(sc["failed"]), 1422)
    rep.check("status pending", int(sc["pending"]), 121)
    rep.check("total successful amount INR", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()), 6457573)
    return rech


def main():
    """Run the audit and cleaning, write data/clean/*.csv and reports/part_a_clean.md."""
    rep, log = Report("part_a_clean", "Part A - Audit and cleaning"), []
    audit(rep)
    subs = clean_subscribers(rep, log)
    rech = clean_recharges(rep, log, subs)

    os.makedirs(CLEAN, exist_ok=True)
    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False, date_format="%Y-%m-%d")
    shutil.copyfile(os.path.join(RAW, "plans.csv"), os.path.join(CLEAN, "plans.csv"))
    log.append(("plans", "copied unchanged", "values changed", 0))
    log.append(("all tables", "missing values filled", "values filled", 0))

    rep.h("Cleaning log")
    rep.table(pd.DataFrame(log, columns=["table", "rule", "measure", "count"]))
    rep.p("No missing value was imputed in Part A: the 104 missing ages, 114 missing payment modes and the blank "
          "next_cycle_recharge_inr values stay missing, because imputation belongs inside the Part B pipeline "
          "after the train/validation/test split, so that no test row can influence the filled values.")
    rep.p(f"Clean outputs: data/clean/subscribers.csv ({len(subs)} rows), data/clean/recharges.csv "
          f"({len(rech)} rows), data/clean/plans.csv (copied unchanged).")
    rep.write()


if __name__ == "__main__":
    main()
