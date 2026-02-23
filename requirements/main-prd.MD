## PRD: Auth Behaviour “Shape” Lab (Synthetic IdP + Token Exchange + Anomaly + Re-baseline)

### 1) Summary

Build a compact, Python-first lab that simulates **Identity Provider (IdP) authentication** and **OAuth/OIDC token exchange** patterns typical of microservice architectures, then performs **behavioural baselining** (“shape”) and **anomaly detection**. The system must support:

1. Synthetic event generation (IdP sign-in + token exchange + refresh + service-to-service)
2. Feature extraction (event + window)
3. Model training + scoring (unsupervised anomaly detection, initially)
4. Behaviour change emulation (inject drift/anomalies)
5. Analyst workflow: **promote** a previously anomalous pattern to baseline so it stops alerting (“learned baseline”)

Expose everything via **FastAPI** and ship a **Postman collection** to run the lab end-to-end.

Build using docker compose system.

---

### 2) Goals

* Provide a realistic synthetic dataset representing:

  * Interactive user sign-ins (success/failure, MFA, step-up)
  * Machine identities (service accounts) using `client_credentials`
  * Token exchange / delegation / on-behalf-of patterns
  * Token refresh behaviour and bursts
  * Microservice-to-microservice auth patterns (client_id/audience/scope)
  * Risk signals (risk_score, geo, ASN, IP reputation placeholder)
* Train an anomaly model on baseline behaviour, score new behaviour, and expose:

  * Anomaly score
  * “Reason codes” (explainability via feature deltas)
  * Drift indicators
* Add a feedback loop:

  * Mark anomalies as “expected” and incorporate into baseline (retrain or update stats)
  * After promotion, the pattern should no longer be flagged as anomalous
* Keep codebase compact, but modular: core compute in separate files, heavily commented.

---

### 3) Non-goals

* Production-grade SIEM/SOAR integration
* Real IdP connectors (Okta/Entra/ForgeRock) in v1
* Deep learning sequence models in v1 (we can add later)
* Long-term persistence at scale (lab defaults to local MongoDb + parquet)

---

### 4) Target Users / Personas

* IAM/security engineers exploring behavioural analytics on auth logs
* Platform engineers validating how microservice token flows “look” under normal and abnormal conditions
* ML-curious engineers wanting a reference lab for anomaly detection + drift + feedback loops

---

### 5) Key Concepts & Definitions

* **Entity**: user account, service principal, client application, or tenant.
* **Event**: a single auth-related record (sign-in, token exchange, token refresh, introspection, logout, etc.)
* **Window**: aggregate of events over a time bucket per entity (e.g., per user per 15 minutes).
* **Shape**: distribution/pattern of features over time for an entity.
* **Anomaly**: window/event deviating from baseline.
* **Promotion to baseline**: an analyst accepts a new pattern; model should adapt so it’s no longer anomalous.

---

### 6) Architecture Overview

**FastAPI** application with modules:

* `synthetic/`: event generators + scenarios
* `storage/`: Mongodb for metadata + parquet for event/features (lab-friendly)
* `features/`: canonical schema + feature extraction (event + window)
* `models/`: train/score pipelines, model registry, evaluation
* `api/`: routers for generate/train/score/feedback/query
* `explain/`: reason codes and deltas
* `tests/`: unit tests + basic integration tests

Minimal external infra. Everything runs locally.

---

### 7) Data Model

#### 7.1 Canonical Event Schema (Pydantic model)

All sources must normalize into this shape:

* `event_id`: UUID
* `timestamp`: datetime (UTC)
* `tenant_id`: str
* `event_type`: enum

  * `SIGN_IN`, `TOKEN_ISSUE`, `TOKEN_EXCHANGE`, `TOKEN_REFRESH`, `TOKEN_INTROSPECT`, `LOGOUT`
* `actor_type`: enum (`HUMAN`, `SERVICE`)
* `actor_id`: str (user_id or service_principal_id)
* `client_id`: str (OAuth client)
* `app_id`: str (target app/resource)
* `audience`: str (aud claim target)
* `scopes`: list[str]
* `grant_type`: enum (`authorization_code`, `refresh_token`, `client_credentials`, `token_exchange`, `urn:ietf:params:oauth:grant-type:jwt-bearer`, etc.)
* `ip`: str
* `asn`: int | None
* `country`: str | None
* `user_agent`: str | None
* `device_id`: str | None
* `mfa_used`: bool
* `step_up`: bool
* `outcome`: enum (`SUCCESS`, `FAILURE`)
* `failure_reason`: str | None
* `risk_score`: float (0-1)
* `lat`, `lon`: float | None (optional; can be derived from country in synthetic)
* `trace_id`: str | None (to correlate microservice flows)
* `metadata`: dict (freeform extensibility)

#### 7.2 Feature Store Outputs

* **Event features** (optional early; mainly for reason codes)
* **Window features** (primary for anomaly detection):

  * Aggregations per `(tenant_id, actor_id, actor_type, window_start, window_size)`
  * Examples:

    * `login_count`, `failure_count`, `mfa_rate`
    * `unique_ip_count`, `unique_country_count`, `unique_asn_count`
    * `new_ip_flag_rate`, `new_country_flag_rate`
    * `token_exchange_count`, `refresh_count`, `client_credentials_count`
    * `entropy_user_agent`, `entropy_client_id`, `entropy_audience`
    * `avg_risk_score`, `p95_risk_score`
    * `impossible_travel_count` (synthetic heuristic)
    * `burstiness` (events per minute)
  * Store as parquet and/or a Mongodb collection.

---

### 8) Synthetic Data Generation

#### 8.1 Baseline Scenarios (Normal)

* Human users:

  * predictable working hours and weekdays
  * stable device/user-agent
  * stable country + ASN with occasional travel
  * MFA used for sensitive apps or elevated risk
* Service principals:

  * regular `client_credentials` token fetches at fixed cadence
  * stable audiences/scopes
  * consistent call volume per service
* Token exchange patterns:

  * gateway/service A exchanges token for downstream service B
  * on-behalf-of flows (actor remains a human but client changes)

#### 8.2 Anomaly/Drift Injectors

* Credential stuffing: high failure burst from rotating IPs/UAs
* Impossible travel: far geo jump in short time
* New ASN/country + low MFA usage
* Service principal suddenly uses interactive or changes audience/scopes
* Refresh storm (bug or compromise)
* Gradual drift: shift working hours over weeks (legitimate change)

Each injector should produce:

* controllable prevalence
* ground-truth labels for evaluation (even if model is unsupervised)

---

### 9) ML Approach (v1)

#### 9.1 Baseline Model

Start with **window-level unsupervised anomaly detection**:

* Isolation Forest (scikit-learn)
* Robust scaling + handling categorical entropy features
* Train per segment:

  * Separate model for `HUMAN` and `SERVICE`
  * Optional: per tenant or global with tenant_id embedding/hashing

#### 9.2 Explainability / Reason Codes (v1)

Not full SHAP at first. Use:

* Feature delta vs entity historical median/rolling mean
* z-score / robust z-score (MAD)
* Return top-K contributors as “reason codes”

Example reason codes:

* `NEW_COUNTRY_SPIKE`
* `LOGIN_FAILURE_BURST`
* `TOKEN_EXCHANGE_SURGE`
* `REFRESH_STORM`
* `AUDIENCE_DIVERGENCE`
* `UNUSUAL_HOUR`

#### 9.3 Promotion to Baseline Workflow

Provide an explicit “feedback” mechanism:

* Analyst marks anomaly windows as `ACCEPTED_BASELINE`
* System writes a **baseline override** record, then:

  * Option A (simple): retrain model including accepted windows
  * Option B (faster): maintain per-entity “expected ranges” and suppress anomalies matching accepted fingerprints
* v1 should implement **Option A** (retrain) for clarity + correctness, and keep Option B as an extension.

Also store:

* `label` per scored window: `UNREVIEWED | CONFIRMED_ANOMALY | ACCEPTED_BASELINE`

---

### 10) API Requirements (FastAPI)

All endpoints return JSON and use Pydantic models with strict validation. Provide OpenAPI automatically.

#### 10.1 Health

* `GET /health`

#### 10.2 Synthetic generation

* `POST /synthetic/generate`

  * body: tenant count, user count, service count, days, baseline scenario, seed
  * returns: dataset_id, record counts, storage locations

* `POST /synthetic/inject`

  * body: dataset_id, injector_type, params (severity, rate, start/end)
  * returns: updated dataset_id or injection_id

#### 10.3 Feature extraction

* `POST /features/build`

  * body: dataset_id, window_size_minutes
  * returns: feature_set_id, counts

#### 10.4 Train

* `POST /model/train`

  * body: feature_set_id, model_type (isoforest), segmenting (human/service), params, seed
  * returns: model_id, metrics (on synthetic labels if available), training summary

#### 10.5 Score

* `POST /model/score`

  * body: model_id, feature_set_id, threshold config
  * returns: run_id, anomalies list (top N), score distribution summary

* `GET /runs/{run_id}/anomalies`

  * query params: actor_type, actor_id, min_score, label

#### 10.6 Feedback / Promotion to baseline

* `POST /feedback/label`

  * body: run_id, window_ids[], label (`CONFIRMED_ANOMALY` or `ACCEPTED_BASELINE`), comment
  * returns: updated counts

* `POST /feedback/promote`

  * body: model_id, run_id, window_ids[] (must be `ACCEPTED_BASELINE`)
  * action: retrain model with accepted windows included
  * returns: new model_id, diff summary

#### 10.7 Query / Explore

* `GET /actors/{actor_id}/shape`

  * returns: baseline feature distributions + recent deltas

---

### 11) Storage & Model Registry

Lab-friendly defaults:

* MongoDB:

  * datasets, feature_sets, models, runs, labels, promotions

* Parquet:

  * events, window_features, scored_windows

Model serialization:

* `joblib` for scikit-learn models
* store metadata: feature list, window size, training time range, params, seed, git commit hash (if available)

---

### 12) ML Best Practices (Acceptance Requirements)

* Reproducibility:

  * global seed used across synthetic generation, feature build, model training
  * persist config JSON for every dataset/run/model
* Data leakage prevention:

  * if synthetic labels exist, they are only used for evaluation, not for training (unless explicitly configured)
* Train/score separation:

  * training uses feature_set + training range
  * scoring uses feature_set + scoring range (can be same in pure lab mode, but API should support split)
* Drift:

  * compute drift stats between baseline and scoring period (KL/JS divergence for categorical; PSI for numeric)
* Metrics:

  * if labels exist: AUROC, precision@k, recall@k
  * otherwise: alert volume and stability metrics

---

### 13) Python Best Practices (Acceptance Requirements)

* Python 3.11+
* `ruff` for linting/formatting, `mypy` for typing, `pytest` for tests
* `pydantic` models for API IO
* `pandas` for feature engineering, `pyarrow` parquet
* Clear module boundaries, docstrings + comments in compute-heavy parts
* Structured logging (`structlog` optional; stdlib logging acceptable)
* No “magic globals” for model state; use explicit storage layer
* `Makefile` or `justfile` tasks:

  * `make lint`, `make test`, `make run`, `make demo`

---

### 14) Testing Requirements

* Unit tests:

  * schema validation
  * deterministic synthetic generation with seed
  * feature extraction correctness on small fixtures
  * model training returns model + expected artifacts
* Integration test (fast):

  * generate → inject → features → train → score → label → promote → score again (expect reduced anomalies for promoted windows)

---

### 15) Operational UX (Postman)

Provide a Postman collection with requests in this recommended order:

1. Health
2. Generate baseline dataset
3. Inject anomaly (e.g., refresh storm)
4. Build features
5. Train model
6. Score
7. Get anomalies
8. Label anomalies as accepted baseline
9. Promote to baseline (retrain)
10. Score again (confirm suppression)

---

### 16) Definition of Done

* `uvicorn` runs FastAPI locally
* End-to-end Postman run works on fresh checkout
* Outputs appear in `data/` (parquet) and `lab` collection (MongoDb)
* After promotion + retrain, previously accepted anomaly patterns are no longer flagged (or significantly reduced)
* Tests pass, lint passes

---

## Recommended Repo Skeleton (Codex-friendly)

```text
auth-shape-lab/
  README.md
  PRD.md
  pyproject.toml
  Makefile
  postman/
    auth-shape-lab.postman_collection.json
  src/
    app/
      main.py
      api/
        routes_health.py
        routes_synthetic.py
        routes_features.py
        routes_models.py
        routes_feedback.py
        routes_query.py
      core/
        config.py
        logging.py
      synthetic/
        generator.py
        injectors.py
        scenarios.py
      normalize/
        schema.py
      features/
        windows.py
        feature_defs.py
      models/
        registry.py
        train.py
        score.py
        drift.py
      explain/
        reasons.py
      storage/
        db.py
        parquet.py
        repositories.py
  tests/
    test_e2e_pipeline.py
    test_synthetic_determinism.py
    test_features.py
    test_models.py
```

---

## Postman Collection (starter JSON)

This is a minimal collection you can paste into `postman/auth-shape-lab.postman_collection.json` and import. Replace `{{baseUrl}}` as needed.

```json
{
  "info": {
    "name": "Auth Shape Lab",
    "_postman_id": "b6c2b0b5-8f3b-4d2f-a4c5-2c9d6a8b7f21",
    "description": "Synthetic IdP + token exchange + anomaly detection lab.",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "variable": [
    { "key": "baseUrl", "value": "http://localhost:8000" },
    { "key": "datasetId", "value": "" },
    { "key": "featureSetId", "value": "" },
    { "key": "modelId", "value": "" },
    { "key": "runId", "value": "" }
  ],
  "item": [
    {
      "name": "Health",
      "request": { "method": "GET", "url": "{{baseUrl}}/health" }
    },
    {
      "name": "Generate Synthetic Baseline",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/synthetic/generate",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"tenants\": 1,\n  \"users_per_tenant\": 50,\n  \"services_per_tenant\": 15,\n  \"days\": 14,\n  \"seed\": 42,\n  \"scenario\": \"baseline_v1\"\n}\n"
        }
      }
    },
    {
      "name": "Inject Anomaly (Refresh Storm)",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/synthetic/inject",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"dataset_id\": \"{{datasetId}}\",\n  \"injector_type\": \"refresh_storm\",\n  \"params\": {\n    \"rate_multiplier\": 10,\n    \"start_day\": 10,\n    \"duration_hours\": 6\n  }\n}\n"
        }
      }
    },
    {
      "name": "Build Features (15m windows)",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/features/build",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"dataset_id\": \"{{datasetId}}\",\n  \"window_size_minutes\": 15\n}\n"
        }
      }
    },
    {
      "name": "Train Model (IsolationForest)",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/model/train",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"feature_set_id\": \"{{featureSetId}}\",\n  \"model_type\": \"isolation_forest\",\n  \"segment_by\": [\"actor_type\"],\n  \"params\": {\n    \"n_estimators\": 200,\n    \"contamination\": 0.01\n  },\n  \"seed\": 42\n}\n"
        }
      }
    },
    {
      "name": "Score",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/model/score",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"model_id\": \"{{modelId}}\",\n  \"feature_set_id\": \"{{featureSetId}}\",\n  \"threshold\": {\n    \"method\": \"quantile\",\n    \"value\": 0.99\n  }\n}\n"
        }
      }
    },
    {
      "name": "List Anomalies",
      "request": {
        "method": "GET",
        "url": "{{baseUrl}}/runs/{{runId}}/anomalies?min_score=0.0&limit=50"
      }
    },
    {
      "name": "Label Anomalies as Accepted Baseline",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/feedback/label",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"run_id\": \"{{runId}}\",\n  \"window_ids\": [\"REPLACE_ME\"],\n  \"label\": \"ACCEPTED_BASELINE\",\n  \"comment\": \"Expected change: new microservice refresh cadence\"\n}\n"
        }
      }
    },
    {
      "name": "Promote to Baseline (Retrain)",
      "request": {
        "method": "POST",
        "header": [{ "key": "Content-Type", "value": "application/json" }],
        "url": "{{baseUrl}}/feedback/promote",
        "body": {
          "mode": "raw",
          "raw": "{\n  \"model_id\": \"{{modelId}}\",\n  \"run_id\": \"{{runId}}\",\n  \"window_ids\": [\"REPLACE_ME\"]\n}\n"
        }
      }
    }
  ]
}
```

> In implementation we’ll add Postman “Tests” scripts to auto-capture `datasetId`, `featureSetId`, `modelId`, and `runId` from responses into variables so you don’t manually paste them.
