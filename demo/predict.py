"""Forecast function for the SSM-CGM-Stream glucose demo (CPU, slim bundle).

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). Research prototype, not medical advice, and it
never raises alerts.

Pipeline, reusing the audited pieces unchanged:

1. Validate the request with ``schemas.ForecastRequest`` (input contract v1).
2. Build a 5 minute window and run ``preprocess.build_model_inputs``: short CGM
   gaps are interpolated as in training, and every channel other than glucose is
   filled with its training median.
3. ``model_io.forecast``: scan the history once from the static initial state
   (``init_stream``) with the pure PyTorch ``chunked`` scan, decode 12 steps, and
   add the last observed glucose, because the model predicts a residual.
4. Sort along the quantile axis so q10 <= q50 <= q90 (the model does not enforce
   it; the audit saw rare crossings on real data).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import model_io, preprocess
from .schemas import BIN_MINUTES, PROFILE_FIELDS, ForecastRequest, Profile, wall_clock_start

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "bundle.pt"
HORIZON_STEPS = 12
NO_PROFILE_WARNING = ("Without a profile the 80% band is too narrow. On held-out data it contained "
                      "the measured value about 74% of the time.")
SOFT_SD_LIMIT = 3.0


@dataclass
class LoadedModel:
    model: Any
    metadata: dict
    bundle_sha256: str


def load_model(path: Path = BUNDLE_PATH) -> LoadedModel:
    """Load the slim bundle on CPU and check the schema enums against its labels."""
    model, metadata = model_io.load(path, scan_mode="chunked", device="cpu")
    maps = metadata["preprocessor"]["static_category_maps"]
    for field, enum in (("participants_study_group", "StudyGroup"), ("demo_sex_at_birth", "Sex")):
        allowed = set(Profile.model_fields[field].annotation.__args__)
        trained = set(maps[field]) - {"__unknown__"}
        if allowed != trained:
            raise RuntimeError(f"schemas.{enum} does not match the labels in the bundle for {field}")
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return LoadedModel(model=model, metadata=metadata, bundle_sha256=sha)


@lru_cache(maxsize=1)
def default_model() -> LoadedModel:
    return load_model()


def _profile_warnings(profile: Dict[str, Any], stats: Dict[str, Dict[str, float]]) -> List[str]:
    out = []
    for name in ("participants_age", "bmi_baseline", "hba1c_percent_baseline"):
        st = stats[name]
        if abs(float(profile[name]) - st["mean"]) > SOFT_SD_LIMIT * st["std"]:
            out.append(f"{name} = {profile[name]:g} is far from the training data (more than 3 standard "
                       "deviations from the training mean). The forecast may be less reliable.")
    return out


def forecast(glucose_mgdl: List[Optional[float]], start: str, profile: Optional[Dict[str, Any]] = None,
             *, interval_minutes: int = BIN_MINUTES, loaded: Optional[LoadedModel] = None) -> Dict[str, Any]:
    """Return a 60 minute forecast (q10, q50, q90) for one glucose history.

    Raises ``pydantic.ValidationError`` when the input breaks contract v1.
    """
    req = ForecastRequest(start=start, interval_minutes=interval_minutes, glucose_mgdl=glucose_mgdl,
                          profile=profile)
    lm = loaded or default_model()
    pre = lm.metadata["preprocessor"]
    prof = req.profile.model_dump() if req.profile is not None else {}

    ts = pd.date_range(wall_clock_start(req.start), periods=len(req.glucose_mgdl), freq=f"{BIN_MINUTES}min")
    window = pd.DataFrame({
        "timestamp_local": ts,
        "cgm_glucose_mean": pd.Series([np.nan if v is None else float(v) for v in req.glucose_mgdl],
                                      dtype="float64"),
    })
    problems = preprocess.validate_window(window)
    if problems:   # schemas.py should already have caught these; never forecast outside training conditions
        raise ValueError("; ".join(problems))
    inputs = preprocess.build_model_inputs(window, prof, pre, horizon_steps=HORIZON_STEPS)
    pred = np.sort(model_io.forecast(lm.model, inputs), axis=-1)   # (12, 3), q10 <= q50 <= q90
    if not np.isfinite(pred).all():
        raise RuntimeError("the model returned a non-finite forecast")

    last = float(inputs["last_glucose"])
    last_ts = ts[-1]
    rows = [{
        "minutes": BIN_MINUTES * (h + 1),
        "timestamp": (last_ts + pd.Timedelta(minutes=BIN_MINUTES * (h + 1))).isoformat(),
        "q10": float(pred[h, 0]), "q50": float(pred[h, 1]), "q90": float(pred[h, 2]),
        "persistence": last,
    } for h in range(HORIZON_STEPS)]
    warnings = [] if prof else [NO_PROFILE_WARNING]
    if prof:
        warnings += _profile_warnings(prof, pre["continuous_stats"])
    return {
        "input_mode": "glucose_plus_profile" if prof else "glucose_only",
        "history_hours": len(req.glucose_mgdl) * BIN_MINUTES / 60.0,
        "last_observed": {"timestamp": last_ts.isoformat(), "glucose_mgdl": last},
        "persistence_mgdl": last,
        "forecast": rows,
        "filled_channels": [c for c in pre["dynamic_reals"] if c != "cgm_glucose_mean"],
        "profile_fields_used": list(PROFILE_FIELDS) if prof else [],
        "warnings": warnings,
    }
