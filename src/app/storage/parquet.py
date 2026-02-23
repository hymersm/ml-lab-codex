"""Parquet-backed storage for events, features, and scoring artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class ParquetStore:
    """Persist dataframe artifacts in deterministic, path-addressable parquet files."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._events_dir = data_dir / "events"
        self._features_dir = data_dir / "features"
        self._scored_dir = data_dir / "scored"
        self._models_dir = data_dir / "models"
        for path in (self._events_dir, self._features_dir, self._scored_dir, self._models_dir):
            path.mkdir(parents=True, exist_ok=True)

    def events_path(self, dataset_id: str) -> Path:
        return self._events_dir / f"{dataset_id}.parquet"

    def features_path(self, feature_set_id: str) -> Path:
        return self._features_dir / f"{feature_set_id}.parquet"

    def scored_path(self, run_id: str) -> Path:
        return self._scored_dir / f"{run_id}.parquet"

    def model_path(self, model_id: str) -> Path:
        return self._models_dir / f"{model_id}.joblib"

    def write_events(self, dataset_id: str, frame: pd.DataFrame) -> Path:
        path = self.events_path(dataset_id)
        sorted_frame = frame.sort_values("timestamp").reset_index(drop=True)
        sorted_frame.to_parquet(path, index=False)
        return path

    def append_events(self, dataset_id: str, injected: pd.DataFrame) -> Path:
        existing = self.read_events(dataset_id)
        merged = pd.concat([existing, injected], ignore_index=True)
        return self.write_events(dataset_id, merged)

    def read_events(self, dataset_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.events_path(dataset_id))

    def write_features(self, feature_set_id: str, frame: pd.DataFrame) -> Path:
        path = self.features_path(feature_set_id)
        frame.sort_values(["window_start", "actor_id"]).reset_index(drop=True).to_parquet(
            path,
            index=False,
        )
        return path

    def read_features(self, feature_set_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.features_path(feature_set_id))

    def write_scored(self, run_id: str, frame: pd.DataFrame) -> Path:
        path = self.scored_path(run_id)
        frame.sort_values(["anomaly_score", "window_start"], ascending=[False, True]).reset_index(
            drop=True,
        ).to_parquet(path, index=False)
        return path

    def read_scored(self, run_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.scored_path(run_id))
