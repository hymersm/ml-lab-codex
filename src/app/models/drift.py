"""Drift computations for baseline-vs-score feature comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected_clean = expected.dropna().astype(float)
    actual_clean = actual.dropna().astype(float)
    if expected_clean.empty or actual_clean.empty:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected_clean, quantiles))
    if len(edges) < 3:
        return 0.0

    expected_hist, _ = np.histogram(expected_clean, bins=edges)
    actual_hist, _ = np.histogram(actual_clean, bins=edges)

    epsilon = 1e-6
    expected_dist = expected_hist / max(expected_hist.sum(), 1)
    actual_dist = actual_hist / max(actual_hist.sum(), 1)

    expected_dist = np.clip(expected_dist, epsilon, None)
    actual_dist = np.clip(actual_dist, epsilon, None)

    return float(np.sum((actual_dist - expected_dist) * np.log(actual_dist / expected_dist)))


def compute_drift(
    baseline: pd.DataFrame,
    scoring: pd.DataFrame,
    feature_columns: list[str],
    segment_field: str | None,
) -> dict[str, Any]:
    """Compute PSI drift summary at global and segment levels."""

    if baseline.empty or scoring.empty:
        return {"global": {"avg_psi": 0.0, "max_psi": 0.0}, "segments": {}}

    def _segment_values(frame: pd.DataFrame) -> pd.Series:
        if segment_field is None:
            return pd.Series(["ALL"] * len(frame), index=frame.index)
        return frame[segment_field].astype(str)

    baseline_seg = baseline.copy()
    scoring_seg = scoring.copy()
    baseline_seg["_segment"] = _segment_values(baseline_seg)
    scoring_seg["_segment"] = _segment_values(scoring_seg)

    summary: dict[str, Any] = {"segments": {}}
    all_values: list[float] = []

    shared_segments = sorted(
        set(baseline_seg["_segment"].unique()).intersection(scoring_seg["_segment"].unique()),
    )
    for segment in shared_segments:
        b = baseline_seg[baseline_seg["_segment"] == segment]
        s = scoring_seg[scoring_seg["_segment"] == segment]
        per_feature: dict[str, float] = {}
        for col in feature_columns:
            if col in b.columns and col in s.columns:
                value = _psi(b[col], s[col])
                per_feature[col] = value
                all_values.append(value)

        if per_feature:
            summary["segments"][segment] = {
                "avg_psi": float(np.mean(list(per_feature.values()))),
                "max_psi": float(np.max(list(per_feature.values()))),
                "features": per_feature,
            }

    if all_values:
        summary["global"] = {
            "avg_psi": float(np.mean(all_values)),
            "max_psi": float(np.max(all_values)),
        }
    else:
        summary["global"] = {"avg_psi": 0.0, "max_psi": 0.0}

    return summary
