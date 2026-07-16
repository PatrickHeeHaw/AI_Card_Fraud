"""
Optional: run this INSTEAD of generate_data.py to use the real Kaggle dataset.

Requires:
    pip install kaggle
    A Kaggle API token at ~/.kaggle/kaggle.json (from kaggle.com/settings)

This pulls "dhanushnarayananr/credit-card-fraud", which already has the exact
columns generate_data.py mimics (distance_from_home, distance_from_last_transaction,
ratio_to_median_purchase_price, repeat_retailer, used_chip, used_pin_number,
online_order, fraud) -- so train_model.py and app.py work unchanged.
"""

import subprocess
import zipfile
import shutil
from pathlib import Path

DATASET = "dhanushnarayananr/credit-card-fraud"
OUT_DIR = Path("data")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(OUT_DIR)],
        check=True,
    )
    zip_path = next(OUT_DIR.glob("*.zip"))
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(OUT_DIR)
    zip_path.unlink()

    csv_files = list(OUT_DIR.glob("*.csv"))
    src_csv = csv_files[0]
    shutil.move(str(src_csv), OUT_DIR / "transactions.csv")
    print(f"Saved real Kaggle dataset to {OUT_DIR / 'transactions.csv'}")


if __name__ == "__main__":
    main()
