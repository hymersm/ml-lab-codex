
## Codex Implementation Guidance (what you should tell it)

When you hand this PRD to Codex, include a short “engineering guardrails” prompt like:

* Use `pyproject.toml` with `ruff`, `mypy`, `pytest`, `pydantic`, `fastapi`, `uvicorn`, `pandas`, `pyarrow`, `scikit-learn`, `joblib`.
* Implement storage via MongoDb (metadata) + parquet (events/features).
* Ensure deterministic generation with a seed threaded through all steps.
* Keep compute in separate modules with docstrings and comments.
* Provide an end-to-end test that runs the pipeline in-process (no network).

---

If you want the next step, I can generate the **initial repo contents** (pyproject, folder tree, FastAPI routers, core Pydantic schemas, and a first synthetic generator + IsolationForest train/score) so you can paste it straight into your project and iterate with Codex from there.
