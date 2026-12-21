"""Create golden test cases for the PHP API.

Run from the ml folder (point --csv at your cleaned dataset):
    python make_parity_fixtures.py --csv "D:\\7th_Semester\\Dev-Ops_Lab\\LendingClub_Project\\data\\cleaned_lending_club.csv"

For every sampled loan it records the probability that the ORIGINAL Python
pipeline gives (the same preprocess_one_record logic that was inside the Flask
app.py). php-api/tests/run_tests.php later checks that PHP gives the same numbers.
Writes: ../php-api/tests/fixtures/parity.json
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUT = ROOT.parent / "php-api" / "tests" / "fixtures" / "parity.json"

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, help="path to cleaned_lending_club.csv")
parser.add_argument("--n", type=int, default=200, help="number of loans to record")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

model = joblib.load(MODELS / "xgb_model.joblib")
bundle = joblib.load(MODELS / "preprocessing_bundle.joblib")
THRESHOLD = float(joblib.load(MODELS / "threshold.joblib"))
FINAL_FEATURES = bundle["final_feature_names"]
RAW_COLUMNS = bundle["raw_input_columns"]


def preprocess_one_record(record: dict) -> pd.DataFrame:
    """Copied unchanged from the Flask app.py (the validated reference)."""
    df = pd.DataFrame([record])

    emp_length_map = bundle["emp_length_map"]
    raw_emp = df.get("emp_length", pd.Series([None])).iloc[0]
    df["emp_length_numeric"] = emp_length_map.get(raw_emp, np.nan)
    df["emp_length_missing"] = int(pd.isna(df["emp_length_numeric"].iloc[0]))
    df["emp_length_numeric"] = df["emp_length_numeric"].fillna(-1)
    if "emp_length" in df.columns:
        df = df.drop(columns=["emp_length"])

    for col, median_val in bundle["medians"].items():
        if col not in df.columns:
            df[col] = median_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(median_val)

    for col in bundle["categorical_cols"]:
        value = df[col].iloc[0] if col in df.columns else None
        for category in bundle["categories"][col][1:]:
            dummy_col = f"{col}_{category}"
            df[dummy_col] = 1 if value == category else 0
        if col in df.columns:
            df = df.drop(columns=[col])

    for col in FINAL_FEATURES:
        if col not in df.columns:
            df[col] = 0
    return df[FINAL_FEATURES].copy()


def clean(value):
    """Make a pandas value JSON-safe: NaN -> null, numbers -> float, text -> str."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return str(value)


data = pd.read_csv(args.csv, usecols=RAW_COLUMNS, nrows=100000)
sample = data.sample(n=min(args.n, len(data)), random_state=args.seed)

cases = []
for _, row in sample.iterrows():
    payload = {col: clean(row[col]) for col in RAW_COLUMNS}
    probability = float(model.predict_proba(preprocess_one_record(payload))[:, 1][0])
    cases.append({"input": payload, "probability": probability,
                  "prediction": int(probability >= THRESHOLD)})

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(cases, fh, separators=(",", ":"), allow_nan=False)

flagged = sum(c["prediction"] for c in cases)
print(f"Wrote {len(cases)} cases to {OUT}")
print(f"{flagged} of them are predicted as default at threshold {THRESHOLD}")
