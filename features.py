"""
features.py - Stage 2, step 1: describe each customer with a few numbers.

An ML model can't read logins and payments like we do. It only understands
numbers. So for each customer we count a few simple things, like
"how many logins came from abroad?". Each customer becomes one row of
numbers: their profile. These numbers are called "features".

This file only reads bank.db. It never opens answer_key.json.

Run it with:   python features.py
"""

import sqlite3

import pandas as pd


def build_features(db_file="bank.db"):
    """Return a table with one row per customer and one column per feature."""
    db = sqlite3.connect(db_file)
    customers = pd.read_sql_query("SELECT customer_id FROM customers", db)
    logins = pd.read_sql_query("SELECT * FROM logins", db)
    payments = pd.read_sql_query("SELECT * FROM transactions", db)
    db.close()

    # Mark each login: was it from abroad? was it at night (before 5 AM)?
    logins["abroad"] = logins["country"] != "US"
    logins["at_night"] = pd.to_datetime(logins["time"]).dt.hour < 5

    # Money sent to other people (not rent, bills or shops).
    transfers = payments[(payments["category"] == "transfer") & (payments["direction"] == "out")]

    # Count things per customer. groupby("customer_id") means "for each customer".
    features = pd.DataFrame(index=customers["customer_id"])
    features["logins_abroad"] = logins.groupby("customer_id")["abroad"].sum()
    features["night_logins"] = logins.groupby("customer_id")["at_night"].sum()
    features["devices_used"] = logins.groupby("customer_id")["device"].nunique()
    features["biggest_transfer"] = transfers.groupby("customer_id")["amount"].max()
    features["payments_abroad"] = (payments["country"] != "US").groupby(payments["customer_id"]).sum()

    # A customer who never did something gets 0 instead of an empty value.
    return features.fillna(0).astype(int)


def main():
    features = build_features()
    print(f"One row of numbers for each of the {len(features)} customers.\n")

    # Three customers we already know (with SEED = 42):
    #   C001 = normal, C010 = stolen account, C196 = on holiday
    print(features.loc[["C001", "C010", "C196"]].to_string())  # to_string() shows every column


if __name__ == "__main__":
    main()
