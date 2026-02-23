"""Scoring pipeline for model inference, thresholding, and reason codes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.explain.reasons import build_reason_codes, reason_codes_json


@dataclass(frozen=True)
class ThresholdConfig:
    method: str
    value: float


def _segment_values(frame: pd.DataFrame, segment_field: str | None) -> pd.Series:
    if segment_field is None:
        return pd.Series(["ALL"] * len(frame), index=frame.index)
    return frame[segment_field].astype(str)


def score_features(
    features: pd.DataFrame,
    artifact: dict[str, Any],
    threshold: ThresholdConfig,
    top_k_reasons: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score feature windows and classify anomalies with configurable thresholding."""

    if features.empty:
        raise ValueError("Cannot score an empty feature set")

    feature_columns = artifact["feature_columns"]
    segment_field: str | None = artifact["segment_field"]
    models: dict[str, Any] = artifact["models"]
    baselines: dict[str, Any] = artifact["baselines"]

    frame = features.copy()
    frame["_segment"] = _segment_values(frame, segment_field)

    scored_frames: list[pd.DataFrame] = []
    threshold_values: dict[str, float] = {}

    for segment, subset in frame.groupby("_segment"):
        model = models.get(str(segment))
        if model is None:
            continue
        x = subset[feature_columns].fillna(0.0)
        scores = -model.score_samples(x)
        scored = subset.copy()
        scored["anomaly_score"] = scores

        if threshold.method == "absolute":
            seg_threshold = float(threshold.value)
        elif threshold.method == "quantile":
            seg_threshold = float(np.quantile(scores, threshold.value))
        else:
            raise ValueError(f"Unsupported threshold method: {threshold.method}")

        threshold_values[str(segment)] = seg_threshold
        scored["is_anomaly"] = (scored["anomaly_score"] >= seg_threshold).astype(int)
        baseline = baselines.get(str(segment), {"median": {}, "mad": {}})
        baseline_median = baseline.get("median", {})
        baseline_mad = baseline.get("mad", {})
        scored["reason_codes"] = scored.apply(
            lambda row, median=baseline_median, mad=baseline_mad: reason_codes_json(
                build_reason_codes(
                    row,
                    median=median,
                    mad=mad,
                    top_k=top_k_reasons,
                )
            ),
            axis=1,
        )
        scored_frames.append(scored)

    if not scored_frames:
        raise ValueError("No matching model segments for scoring input")

    output = pd.concat(scored_frames, ignore_index=True)

    # Promotion retraining carries accepted windows; suppressing those exact
    # windows keeps analyst feedback deterministic across reruns.
    accepted = set(artifact.get("accepted_window_ids", []))
    if accepted:
        mask = output["window_id"].isin(accepted)
        output.loc[mask, "is_anomaly"] = 0

    output["label"] = "UNREVIEWED"

    summary = {
        "rows": int(len(output)),
        "anomaly_count": int(output["is_anomaly"].sum()),
        "score_mean": float(output["anomaly_score"].mean()),
        "score_p95": float(output["anomaly_score"].quantile(0.95)),
        "thresholds": threshold_values,
    }

    return output.sort_values("anomaly_score", ascending=False).reset_index(drop=True), summary
