# PHP REST API (LendingClub default risk)

Serves the XGBoost model trained in `ml/` as a REST API. The model is exported to JSON
(`ml/export_for_php.py`) and evaluated by plain PHP, so the container needs no Python.

| Method | Path | Purpose |
|---|---|---|
| GET  | /api/health     | service status |
| GET  | /api/schema     | form fields and category options |
| GET  | /api/model-info | model metadata (versions, trees, threshold) |
| POST | /api/predict    | default probability, label and recommendations |

Environment variable: `CORS_ALLOWED_ORIGINS` (comma separated, default `*`).

## Rebuild the model files
    cd ml
    python export_for_php.py
    python make_parity_fixtures.py --csv <path to cleaned_lending_club.csv>

## Run the tests (also run during `docker build`)
    php tests/run_tests.php
