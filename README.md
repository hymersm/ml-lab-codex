# Auth Shape Lab

Python-first lab for synthetic IdP/token-flow behavior generation, window feature extraction, unsupervised anomaly detection, and analyst feedback promotion to baseline.

## Stack

- FastAPI + Pydantic
- MongoDB metadata storage
- Parquet artifact storage (events/features/scored windows)
- scikit-learn IsolationForest with reason codes
- Docker Compose infrastructure (`api` + `mongo`)

## Quick start

```bash
python3 -m pip install .
make run
```

API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Docker compose

```bash
docker compose up --build
```

This starts:
- `mongo` on `localhost:27017`
- `api` on `localhost:8000`

## Make targets

```bash
make lint
make test
make run
make demo
```

## Determinism

A seed is threaded through generation, injection, and model training. Dataset/model metadata stores the seed and request configs so each run is reproducible.

## Tests

The e2e test is in-process (FastAPI `TestClient`) and uses `mongomock://` so it does not require network access.

