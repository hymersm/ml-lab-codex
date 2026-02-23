"""Reason-code generation from robust feature deltas against baseline stats."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from app.features.feature_defs import REASON_CODE_BY_FEATURE


def _reason_from_feature(feature: str) -> str:
    return REASON_CODE_BY_FEATURE.get(feature, f"FEATURE_DELTA_{feature.upper()}")


def build_reason_codes(
    frame: pd.Series,
    median: dict[str, float],
    mad: dict[str, float],
    top_k: int = 3,
) -> list[str]:
    """Convert feature deltas into top-k deterministic reason codes."""

    scores: list[tuple[str, float]] = []
    for feature, med in median.items():
        if feature not in frame:
            continue
        value = float(frame[feature])
        denom = float(mad.get(feature, 0.0)) + 1e-6
        z = abs(value - med) / denom
        if np.isfinite(z) and z >= 2.0:
            scores.append((_reason_from_feature(feature), z))

    scores.sort(key=lambda item: item[1], reverse=True)
    deduped: list[str] = []
    seen: set[str] = set()
    for code, _ in scores:
        if code in seen:
            continue
        seen.add(code)
        deduped.append(code)
        if len(deduped) >= top_k:
            break

    if not deduped:
        return ["LOW_SIGNAL_OUTLIER"]
    return deduped


def reason_codes_json(codes: list[str]) -> str:
    return json.dumps(codes)


def parse_reason_codes(raw: str) -> list[str]:
    payload: Any = json.loads(raw)
    if isinstance(payload, list) and all(isinstance(v, str) for v in payload):
        return payload
    return ["LOW_SIGNAL_OUTLIER"]
