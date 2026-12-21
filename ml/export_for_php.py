"""Export the trained model and preprocessing bundle for the PHP API.

Run from the ml folder:   python export_for_php.py

Reads : models/xgb_model.joblib, models/preprocessing_bundle.joblib, models/threshold.joblib
Writes: ../php-api/storage/model.json       (compact XGBoost trees)
        ../php-api/storage/preprocess.json  (medians, categories, feature order, threshold)

PHP cannot load a joblib file, so the 200 decision trees are written as plain
JSON arrays and walked by src/XgbModel.php. tests/run_tests.php then proves that
PHP and Python give the same probabilities.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import xgboost

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUT = ROOT.parent / "php-api" / "storage"
OUT.mkdir(parents=True, exist_ok=True)


def f32(value):
    """Shortest decimal text that still round-trips to the same float32."""
    return float(f"{np.float32(value):.9g}")


model = joblib.load(MODELS / "xgb_model.joblib")
bundle = joblib.load(MODELS / "preprocessing_bundle.joblib")
threshold = float(joblib.load(MODELS / "threshold.joblib"))

booster = model.get_booster()
raw = json.loads(bytes(booster.save_raw(raw_format="json")))
learner = raw["learner"]
param = learner["learner_model_param"]

# ---- sanity checks: this exporter only supports what the project uses ----
assert learner["objective"]["name"] == "binary:logistic", "Only binary:logistic is supported"
assert learner["gradient_booster"]["name"] == "gbtree", "Only gbtree is supported"
n_features = int(param["num_feature"])
assert n_features == len(bundle["final_feature_names"]), "Feature count differs from the bundle"

# base_score is stored as a probability (some versions write it as "[0.5]")
base_score = float(str(param["base_score"]).strip("[]").split(",")[0])
base_margin = math.log(base_score / (1.0 - base_score))

trees = []
for tree in learner["gradient_booster"]["model"]["trees"]:
    assert all(t == 0 for t in tree["split_type"]), "Categorical splits are not supported"
    trees.append({
        "l": tree["left_children"],                        # -1 marks a leaf
        "r": tree["right_children"],
        "f": tree["split_indices"],                        # feature index of each split
        "t": [f32(v) for v in tree["split_conditions"]],   # split threshold, or the leaf value on a leaf
        "d": [1 if v else 0 for v in tree["default_left"]],  # where missing values go
    })

params = model.get_params()
meta = {
    "xgboost_version": xgboost.__version__,
    "n_trees": len(trees),
    "n_features": n_features,
    "objective": "binary:logistic",
    "max_depth": params.get("max_depth"),
    "learning_rate": params.get("learning_rate"),
    "scale_pos_weight": params.get("scale_pos_weight"),
    "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}

with open(OUT / "model.json", "w", encoding="utf-8") as fh:
    json.dump({"n_features": n_features, "base_margin": base_margin, "meta": meta, "trees": trees},
              fh, separators=(",", ":"), allow_nan=False)

preprocess = {
    "raw_columns": list(bundle["raw_input_columns"]),
    "numeric_columns": list(bundle["medians"].keys()),
    "medians": {k: float(v) for k, v in bundle["medians"].items()},
    "categorical_columns": list(bundle["categorical_cols"]),
    "categories": {k: [str(c) for c in v] for k, v in bundle["categories"].items()},
    "emp_length_map": {k: int(v) for k, v in bundle["emp_length_map"].items()},
    "final_feature_names": list(bundle["final_feature_names"]),
    "threshold": threshold,
}
with open(OUT / "preprocess.json", "w", encoding="utf-8") as fh:
    json.dump(preprocess, fh, separators=(",", ":"), allow_nan=False)

size_mb = (OUT / "model.json").stat().st_size / (1024 * 1024)
print(f"Exported {len(trees)} trees, {n_features} features, base margin {base_margin:.6f}")
print(f"model.json {size_mb:.2f} MB, threshold {threshold}, XGBoost {xgboost.__version__}")
print(f"Files written to {OUT}")
