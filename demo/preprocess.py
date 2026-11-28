"""Standalone request preprocessing for the SSM-CGM-Stream demo (numpy and pandas only).

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

This mirrors, operation for operation, the inference-relevant parts of
``ssmcgm.data.aireadi``:

* ``prepare_aireadi_panel``: time features from the local wall-clock timestamp,
  ``predmeal_flag = 0``, the clean-segment gap rules and ``_impute_clean_segment``.
* ``AireadiPreprocessor``: median fill then ``(x - mean) / std`` with train stats,
  in float32 for frames and float64-then-float32 for static reals.
* ``create_scenario_values_and_masks``: masks are ``notna`` after imputation, and
  ``predmeal_flag`` always has mask 0.

It does not import ``ssmcgm``, so it can ship in the demo package on its own.
The parity tests in ``test_preprocess_parity.py`` check it against the originals.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

BIN_MINUTES = 5
# From ssmcgm.data.aireadi.CLEAN_GAP_THRESHOLDS_BINS (do not edit independently).
GAP_LIMIT_BINS = {
    "cgm_glucose_mean": 6,
    "heart_rate_mean": 12,
    "respiratory_rate_mean": 12,
    "activity_steps_per_min": 12,
}
TIME_FEATURES = ["minute_of_day", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]


def time_features(timestamps) -> pd.DataFrame:
    """Five time features from local wall-clock time (tz info is dropped, not converted)."""
    ts = pd.Series(pd.to_datetime(timestamps))
    local_naive = ts.dt.tz_localize(None) if getattr(ts.dt, "tz", None) is not None else ts
    seconds = local_naive.dt.hour * 3600 + local_naive.dt.minute * 60 + local_naive.dt.second
    out = pd.DataFrame(index=ts.index)
    out["minute_of_day"] = (seconds // 60).astype("float32")
    angle = 2.0 * np.pi * seconds / 86400.0
    out["tod_sin"] = np.sin(angle).astype("float32")
    out["tod_cos"] = np.cos(angle).astype("float32")
    dow_angle = 2.0 * np.pi * local_naive.dt.day_of_week.astype(float) / 7.0
    out["dow_sin"] = np.sin(dow_angle).astype("float32")
    out["dow_cos"] = np.cos(dow_angle).astype("float32")
    return out


def longest_nan_run(values: pd.Series) -> int:
    is_null = values.isna().to_numpy()
    best = run = 0
    for v in is_null:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def validate_window(df: pd.DataFrame, *, timestamp_col: str = "timestamp_local",
                    min_steps: int = 1) -> List[str]:
    """Return the training-condition violations for one uploaded window (empty if valid)."""
    errors: List[str] = []
    ts = pd.to_datetime(df[timestamp_col])
    if len(df) < min_steps:
        errors.append(f"history has {len(df)} bins, need at least {min_steps}")
    if len(ts) > 1:
        d = ts.diff().iloc[1:]
        if not bool((d == pd.Timedelta(minutes=BIN_MINUTES)).all()):
            errors.append("timestamps must be contiguous 5 minute bins (training splits streams at any other step)")
    if (ts.dt.second != 0).any() or (ts.dt.minute % BIN_MINUTES != 0).any():
        errors.append("timestamps must sit on the 5 minute grid")
    for col, limit in GAP_LIMIT_BINS.items():
        if col in df.columns:
            run = longest_nan_run(pd.to_numeric(df[col], errors="coerce"))
            if run > limit:
                errors.append(f"{col} has a {run} bin gap, training allows at most {limit}")
    if "cgm_glucose_mean" not in df.columns:
        errors.append("cgm_glucose_mean is required")
    elif pd.isna(pd.to_numeric(df["cgm_glucose_mean"], errors="coerce").iloc[-1]):
        errors.append("the last glucose value must be observed (it is the forecast anchor)")
    return errors


def impute_like_training(df: pd.DataFrame) -> pd.DataFrame:
    """Same as ``_impute_clean_segment``: interpolate short gaps, steps NaN -> 0."""
    seg = df.copy()
    for col in ("cgm_glucose_mean", "heart_rate_mean", "respiratory_rate_mean"):
        if col in seg.columns:
            seg[col] = seg[col].interpolate("linear", limit=GAP_LIMIT_BINS[col])
    if "activity_steps_per_min" in seg.columns:
        seg["activity_steps_per_min"] = seg["activity_steps_per_min"].fillna(0.0)
    return seg


def scale_frame(df: pd.DataFrame, cols: Sequence[str], stats: Mapping[str, Mapping[str, float]]) -> np.ndarray:
    arrs = []
    for col in cols:
        st = stats.get(col, {"median": 0.0, "mean": 0.0, "std": 1.0})
        raw = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        values = pd.to_numeric(raw, errors="coerce").fillna(st["median"]).to_numpy(dtype="float32")
        arrs.append(((values - st["mean"]) / st["std"]).astype("float32"))
    if not arrs:
        return np.zeros((len(df), 0), dtype="float32")
    return np.stack(arrs, axis=1)


def static_reals(profile: Mapping[str, object], cols: Sequence[str], stats) -> np.ndarray:
    vals = []
    for col in cols:
        st = stats.get(col, {"median": 0.0, "mean": 0.0, "std": 1.0})
        raw = pd.to_numeric(pd.Series([profile.get(col, np.nan)]), errors="coerce").iloc[0]
        if pd.isna(raw):
            raw = st["median"]
        vals.append((float(raw) - st["mean"]) / st["std"])
    return np.asarray(vals, dtype="float32")


def static_cats(profile: Mapping[str, object], cols: Sequence[str], maps) -> np.ndarray:
    vals = []
    for col in cols:
        mapping = maps.get(col, {"__unknown__": 0})
        raw = profile.get(col, "__missing__")
        key = "__missing__" if pd.isna(raw) else str(raw)
        vals.append(mapping.get(key, 0))
    return np.asarray(vals, dtype="int64")


def build_model_inputs(window: pd.DataFrame, profile: Mapping[str, object], pre: Mapping[str, object],
                       *, timestamp_col: str = "timestamp_local", horizon_steps: int = 12,
                       impute: bool = True) -> Dict[str, np.ndarray]:
    """Turn one validated window into the arrays the model consumes.

    ``pre`` is the checkpoint ``metadata["preprocessor"]`` dict. Future scenario
    values are zeros with mask 0 (``forecast_only``); see ``scenario_inputs`` for
    proxy modes. Returns float32/int64 arrays plus ``last_glucose`` in mg/dL.
    """
    stats = pre["continuous_stats"]
    w = window.reset_index(drop=True)
    if impute:
        w = impute_like_training(w)
    tf = time_features(w[timestamp_col])
    w = pd.concat([w.drop(columns=[c for c in TIME_FEATURES if c in w.columns]), tf], axis=1)
    if "predmeal_flag" not in w.columns:
        w["predmeal_flag"] = 0.0
    last_ts = pd.to_datetime(w[timestamp_col]).iloc[-1]
    fut_ts = [last_ts + pd.Timedelta(minutes=BIN_MINUTES * (h + 1)) for h in range(horizon_steps)]
    fut = time_features(pd.Series(fut_ts))
    n_scn = len(pre["scenario_reals"])
    return {
        "dynamic": scale_frame(w, pre["dynamic_reals"], stats),
        "time_future": scale_frame(fut, pre["time_reals"], stats),
        "time_history": scale_frame(w, pre["time_reals"], stats),
        "scenario_values": np.zeros((horizon_steps, n_scn), dtype="float32"),
        "scenario_mask": np.zeros((horizon_steps, n_scn), dtype="float32"),
        "static_cont": static_reals(profile, pre["static_reals"], stats),
        "static_cat": static_cats(profile, pre["static_categoricals"], pre["static_category_maps"]),
        "last_glucose": np.float32(pd.to_numeric(w["cgm_glucose_mean"]).iloc[-1]),
        "future_timestamps": np.asarray(fut_ts, dtype="datetime64[ns]"),
    }


def history_scenario_masks(window: pd.DataFrame, scenario_reals: Sequence[str]) -> np.ndarray:
    """Factual masks as built in training (notna after imputation, predmeal always 0)."""
    out = []
    for col in scenario_reals:
        if col == "predmeal_flag" or col not in window.columns:
            out.append(np.zeros(len(window), dtype="float32"))
        else:
            out.append(pd.to_numeric(window[col], errors="coerce").notna().to_numpy(dtype="float32"))
    return np.stack(out, axis=1)
