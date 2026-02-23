"""Training routines for unsupervised auth behavior anomaly models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from app.features.feature_defs import WINDOW_FEATURE_COLUMNS


@dataclass(frozen=True)
class TrainConfig:
    model_type: str
    seed: int
    contamination: float
    n_estimators: int
    segment_by_actor_type: bool = True
    accepted_window_ids: tuple[str, ...] = ()


def _mad(values: pd.Series) -> float:
    median = float(values.median())
    return float((values - median).abs().median())


def _segment_value(frame: pd.DataFrame, segment_by_actor_type: bool) -> pd.Series:
    if segment_by_actor_type:
        return frame["actor_type"].astype(str)
    return pd.Series(["ALL"] * len(frame), index=frame.index)


def train_isolation_forest(
    features: pd.DataFrame,
    config: TrainConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train an IsolationForest model per configured segment.

    Accepted-baseline windows are upweighted by deterministic duplication to
    emulate baseline promotion retraining behavior.
    """

    if features.empty:
        raise ValueError("Cannot train with an empty feature set")

    frame = features.copy()
    frame["segment"] = _segment_value(frame, config.segment_by_actor_type)

    models: dict[str, Pipeline] = {}
    baselines: dict[str, dict[str, dict[str, float]]] = {}
    training_summary: dict[str, Any] = {
        "model_type": config.model_type,
        "seed": config.seed,
        "segments": {},
        "metrics": {},
    }

    for segment, subset in frame.groupby("segment"):
        model = Pipeline(
            steps=[
                ("scaler", RobustScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=config.n_estimators,
                        contamination=config.contamination,
                        random_state=config.seed,
                    ),
                ),
            ]
        )

        x = subset[WINDOW_FEATURE_COLUMNS].fillna(0.0)

        promoted = subset[subset["window_id"].isin(config.accepted_window_ids)]
        if not promoted.empty:
            # Upweight accepted windows to shift normality around promoted shape.
            boosted = pd.concat([x] + [promoted[WINDOW_FEATURE_COLUMNS]] * 40, ignore_index=True)
            fit_x = boosted.fillna(0.0)
        else:
            fit_x = x

        model.fit(fit_x)
        models[str(segment)] = model

        scores = -model.score_samples(x)
        quantiles = {
            "p50": float(np.quantile(scores, 0.50)),
            "p90": float(np.quantile(scores, 0.90)),
            "p95": float(np.quantile(scores, 0.95)),
            "p99": float(np.quantile(scores, 0.99)),
        }

        medians = {col: float(fit_x[col].median()) for col in WINDOW_FEATURE_COLUMNS}
        mads = {col: _mad(fit_x[col]) for col in WINDOW_FEATURE_COLUMNS}
        baselines[str(segment)] = {
            "median": medians,
            "mad": mads,
        }

        training_summary["segments"][str(segment)] = {
            "rows": int(len(subset)),
            "score_quantiles": quantiles,
        }

        if "has_anomaly" in subset.columns:
            y_true = subset["has_anomaly"].astype(int)
            if y_true.nunique() >= 2:
                auroc = float(roc_auc_score(y_true, scores))
                k = max(1, int(np.ceil(len(scores) * config.contamination)))
                top_idx = np.argsort(scores)[::-1][:k]
                y_pred = np.zeros_like(y_true, dtype=int)
                y_pred[top_idx] = 1
                precision = float(precision_score(y_true, y_pred, zero_division=0))
                recall = float(recall_score(y_true, y_pred, zero_division=0))
                training_summary["metrics"][str(segment)] = {
                    "auroc": auroc,
                    "precision_at_k": precision,
                    "recall_at_k": recall,
                    "k": k,
                }

    artifact: dict[str, Any] = {
        "model_type": config.model_type,
        "seed": config.seed,
        "feature_columns": WINDOW_FEATURE_COLUMNS,
        "segment_field": "actor_type" if config.segment_by_actor_type else None,
        "models": models,
        "baselines": baselines,
        "accepted_window_ids": sorted(set(config.accepted_window_ids)),
    }

    return artifact, training_summary
