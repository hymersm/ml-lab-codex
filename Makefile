PYTHON ?= python3
UVICORN ?= uvicorn
APP_MODULE ?= app.main:app

.PHONY: lint test run demo

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest -q

run:
	$(UVICORN) $(APP_MODULE) --host 0.0.0.0 --port 8000 --reload

demo: run
