"""Model artifact registry helpers for joblib persistence."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import joblib


def save_artifact(path: Path, artifact: dict[str, Any]) -> None:
    """Persist an sklearn-compatible artifact bundle to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path) -> dict[str, Any]:
    """Load a previously persisted artifact bundle."""

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError("Model artifact is not a dictionary payload")
    return payload


def current_git_commit() -> str | None:
    """Return current git commit hash when available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    commit = result.stdout.strip()
    return commit or None
