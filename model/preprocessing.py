from __future__ import annotations

import numpy as np
import pandas as pd
import os, sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.predict import FEATURES, LOOK_BACK


def build_feature_row_from_payload(payload: dict) -> pd.DataFrame:
    """Build a single-row DataFrame compatible with XGB feature set.

    Payload should include weather features (humidity, pressure, wind_speed,
    wind_direction, precipitation, cloudcover) and either `recent_temps` (list)
    or explicit lag fields like `temperature_lag_1`, `temperature_lag_2`, ...
    """
    base = {}
    # copy weather features if present
    for f in ["humidity", "pressure", "wind_speed", "wind_direction", "precipitation", "cloudcover"]:
        if f in payload:
            base[f] = float(payload[f])
        else:
            base[f] = np.nan

    # prepare temperature lags
    lags = {}
    if "recent_temps" in payload and isinstance(payload["recent_temps"], (list, tuple)):
        recent = [float(x) for x in payload["recent_temps"]]
        # ensure we have at least LOOK_BACK values for building lags; pad with last value
        if not recent:
            last = base.get("temperature", 0.0)
            recent = [last]
        for i in range(1, 49):
            if len(recent) >= i:
                lags[f"temperature_lag_{i}"] = float(recent[-i])
            else:
                lags[f"temperature_lag_{i}"] = float(recent[0])
    else:
        # look for explicit lag fields in payload, fallback to provided 'temperature' or 0
        temp0 = float(payload.get("temperature", 0.0))
        for i in range(1, 49):
            key = f"temperature_lag_{i}"
            if key in payload:
                lags[key] = float(payload[key])
            else:
                lags[key] = temp0

    # merge fields according to FEATURES order
    row = {}
    for feat in FEATURES:
        if feat in base:
            row[feat] = base[feat]
        elif feat in lags:
            row[feat] = lags[feat]
        else:
            # fallback
            row[feat] = np.nan

    df = pd.DataFrame([row])
    return df
