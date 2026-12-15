"""
isolation_forest.py - Stage 2, step 2: our first detective.

Isolation Forest is a classic machine learning model for finding the
"odd ones out". It looks at every customer's numbers (from features.py)
and gives each customer an oddness score. Customers whose numbers are very
different from everyone else's get the highest scores.

It only gets the numbers. It never opens answer_key.json.

Run it with:   python isolation_forest.py
"""

from sklearn.ensemble import IsolationForest

from features import build_features

HOW_MANY_TO_FLAG = 5  # the detective names its top 5 suspects


def rank_customers(db_file="bank.db"):
    """Return every customer with an oddness score, most unusual first."""
    features = build_features(db_file)

    # Create the model and let it learn what "normal" numbers look like.
    # random_state works like SEED: the same result on every run.
    model = IsolationForest(random_state=42)
    model.fit(features)

    # score_samples() gives odd customers LOW scores. We flip the sign,
    # so a HIGHER oddness means MORE unusual. Easier to read.
    oddness = -model.score_samples(features)
    features["oddness"] = oddness.round(3)

    return features.sort_values("oddness", ascending=False)


def find_suspects(how_many=HOW_MANY_TO_FLAG, db_file="bank.db"):
    """Return the most unusual customers, most unusual first."""
    return rank_customers(db_file).head(how_many)


def main():
    suspects = find_suspects()
    print(f"Isolation Forest's top {HOW_MANY_TO_FLAG} suspects, most unusual first:\n")
    print(suspects.to_string())


if __name__ == "__main__":
    main()
