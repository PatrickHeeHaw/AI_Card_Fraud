"""
Generates a synthetic credit-card-transaction dataset that mirrors the schema
of the real Kaggle dataset: "Credit Card Fraud Detection"
(dhanushnarayananr/credit-card-fraud on Kaggle).

Why synthetic instead of downloading directly here: this sandbox has no
network access to kaggle.com. The schema, feature distributions, and the
underlying fraud logic below are modeled after the real dataset's documented
statistics (fraud rate ~8.7%, fraud transactions skew toward large distances,
high price ratios, online orders, and no-chip usage).

To use the REAL Kaggle data instead, see src/load_real_kaggle_data.py --
it's a drop-in replacement that writes the same data/transactions.csv shape.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_ROWS = 60_000
FRAUD_RATE = 0.09  # ~9%, matching the real dataset's imbalance


def generate(n_rows: int = N_ROWS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    def sample_block(n, fraud: bool):
        if fraud:
            distance_from_home = RNG.gamma(shape=2.0, scale=40, size=n)
            distance_from_last_transaction = RNG.gamma(shape=1.5, scale=25, size=n)
            ratio_to_median_purchase_price = RNG.gamma(shape=3.0, scale=2.2, size=n)
            repeat_retailer = RNG.binomial(1, 0.35, size=n)
            used_chip = RNG.binomial(1, 0.15, size=n)
            used_pin_number = RNG.binomial(1, 0.05, size=n)
            online_order = RNG.binomial(1, 0.85, size=n)
        else:
            distance_from_home = RNG.gamma(shape=1.2, scale=6, size=n)
            distance_from_last_transaction = RNG.gamma(shape=1.0, scale=4, size=n)
            ratio_to_median_purchase_price = RNG.gamma(shape=2.0, scale=0.6, size=n)
            repeat_retailer = RNG.binomial(1, 0.85, size=n)
            used_chip = RNG.binomial(1, 0.75, size=n)
            used_pin_number = RNG.binomial(1, 0.45, size=n)
            online_order = RNG.binomial(1, 0.35, size=n)

        return pd.DataFrame({
            "distance_from_home": distance_from_home,
            "distance_from_last_transaction": distance_from_last_transaction,
            "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
            "repeat_retailer": repeat_retailer,
            "used_chip": used_chip,
            "used_pin_number": used_pin_number,
            "online_order": online_order,
            "fraud": int(fraud),
        })

    df = pd.concat([
        sample_block(n_legit, fraud=False),
        sample_block(n_fraud, fraud=True),
    ], ignore_index=True)

    # small amount of label noise so the problem isn't trivially separable
    flip_idx = RNG.choice(df.index, size=int(0.01 * n_rows), replace=False)
    df.loc[flip_idx, "fraud"] = 1 - df.loc[flip_idx, "fraud"]

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Wrote data/transactions.csv with {len(df):,} rows")
    print(df["fraud"].value_counts(normalize=True))
