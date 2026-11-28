"""Synthetic 5 minute multimodal traces for the SSM-CGM-Stream demo.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Synthetic traces demonstrate the pipeline. They do not validate the model: they
are not drawn from AI-READI participants, and a forecast on them says nothing about
accuracy on real people. Levels are hand-set physiology plus, for channels with no
obvious generative story, the training-set median (an aggregate stored in the
checkpoint), so no participant-level value enters.

Three labelled scenarios end at the forecast anchor:

* ``stable``: daytime, glucose near 105 mg/dL with small noise.
* ``post_meal``: a meal 30 minutes before the anchor, glucose still rising.
* ``overnight``: anchor at 03:00, sleep stages active, low heart rate.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

BIN = 5
STEPS_PER_DAY = 24 * 60 // BIN
LABELS = ("stable", "post_meal", "overnight")
# A fixed synthetic profile built from round, plausible values (not a participant).
DEFAULT_PROFILE = {
    "participants_age": 55, "bmi_baseline": 27.0, "hba1c_percent_baseline": 5.6,
    "participants_study_group": "healthy", "participants_clinical_site": "__unknown__",
    "demo_sex_at_birth": "__unknown__",
}


def _meal_curve(n: int, meal_steps, rng, amp=(35.0, 70.0)) -> np.ndarray:
    """Gamma-shaped excursions (peak ~45 min, return ~2.5 h) at the given step indices."""
    out = np.zeros(n)
    t = np.arange(n)
    for s in meal_steps:
        a = rng.uniform(*amp)
        dt = (t - s) * BIN / 60.0
        k = np.where(dt > 0, dt ** 2 * np.exp(-dt / 0.38), 0.0)
        out += a * k / (0.76 ** 2 * np.exp(-2.0))
    return out


def make_trace(label: str = "stable", *, hours: float = 48.0, seed: int = 0,
               stats: Optional[Mapping[str, Mapping[str, float]]] = None,
               start: Optional[str] = None) -> pd.DataFrame:
    """One synthetic window of ``hours`` ending at the scenario's anchor time."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    rng = np.random.default_rng(seed)
    n = int(round(hours * 60 / BIN))
    anchor_clock = {"stable": "11:00", "post_meal": "13:30", "overnight": "03:00"}[label]
    if start is None:
        end = pd.Timestamp(f"2026-03-04 {anchor_clock}")
        ts = pd.date_range(end=end, periods=n, freq=f"{BIN}min")
    else:
        ts = pd.date_range(start=pd.Timestamp(start), periods=n, freq=f"{BIN}min")
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0

    asleep = (hour >= 23.0) | (hour < 6.5)
    meals = []
    for day in np.unique(ts.normalize()):
        for h in (7.5, 12.75, 19.0):
            when = pd.Timestamp(day) + pd.Timedelta(hours=h + rng.normal(0, 0.25))
            idx = np.searchsorted(ts.values, np.datetime64(when))
            if 0 < idx < n:
                meals.append(idx)
    if label == "post_meal":
        meals = [m for m in meals if m < n - 18] + [n - 7]   # meal 30 min before anchor
    base = 100.0 + 6.0 * np.sin(2 * np.pi * (hour - 4.0) / 24.0)   # mild dawn rise
    glucose = base + _meal_curve(n, meals, rng)
    glucose += np.cumsum(rng.normal(0, 0.6, n)) * 0.15 + rng.normal(0, 2.0, n)
    glucose = np.clip(glucose, 55.0, 320.0)

    activity = np.zeros(n)
    for day in np.unique(ts.normalize()):
        s = np.searchsorted(ts.values, np.datetime64(pd.Timestamp(day) + pd.Timedelta(hours=17.5)))
        activity[s:s + 6] = rng.uniform(60, 110)               # a 30 minute walk
    awake_steps = np.where(asleep, 0.0, rng.gamma(0.6, 8.0, n))
    steps = np.maximum(activity, awake_steps * (rng.random(n) < 0.35))

    hr = np.where(asleep, 58.0, 72.0) + 0.35 * steps + rng.normal(0, 2.5, n)
    rr = np.where(asleep, 13.5, 15.0) + rng.normal(0, 0.6, n)
    stress = np.clip(np.where(asleep, 15.0, 45.0) + 0.2 * steps + rng.normal(0, 8, n), 1, 99)
    sleep_stage = rng.choice(4, size=n, p=[0.08, 0.52, 0.2, 0.2])   # awake/light/deep/rem
    df = pd.DataFrame({"timestamp_local": ts})
    df["cgm_glucose_mean"] = glucose.round(0)
    df["cgm_count"] = 1.0
    df["calories_per_min"] = 1.1 + 0.05 * steps
    df["calories_total"] = df["calories_per_min"] * BIN
    df["heart_rate_mean"] = hr
    df["heart_rate_std"] = np.abs(rng.normal(2.0, 0.8, n)) + 0.03 * steps
    df["heart_rate_min"] = hr - df["heart_rate_std"]
    df["heart_rate_max"] = hr + df["heart_rate_std"]
    df["heart_rate_count"] = 4.0
    df["heart_rate_device_availability"] = 1.0
    df["respiratory_rate_mean"] = rr
    df["respiratory_rate_std"] = np.abs(rng.normal(0.45, 0.15, n))
    df["respiratory_rate_min"] = rr - df["respiratory_rate_std"]
    df["respiratory_rate_max"] = rr + df["respiratory_rate_std"]
    df["respiratory_rate_count"] = 5.0
    df["respiratory_rate_device_availability"] = 1.0
    df["oxygen_saturation_mean"] = np.nan                     # usually absent in training
    df["oxygen_saturation_count"] = 0.0
    df["oxygen_saturation_device_availability"] = 0.0
    df["stress_level_mean"] = stress
    df["stress_level_std"] = np.abs(rng.normal(4.0, 1.5, n))
    df["stress_level_min"] = stress - df["stress_level_std"]
    df["stress_level_max"] = stress + df["stress_level_std"]
    df["stress_level_count"] = 5.0
    df["stress_level_device_availability"] = 1.0
    for j, name in enumerate(["awake", "light", "deep", "rem"]):
        df[f"sleep_stage_{name}"] = np.where(asleep, (sleep_stage == j).astype(float), 0.0)
    df["sleep_stage_unknown"] = 0.0
    df["sleep_transitions"] = np.where(asleep, (np.diff(sleep_stage, prepend=sleep_stage[0]) != 0).astype(float), 0.0)
    df["sleep_efficiency"] = 1.0
    walking = (steps > 20).astype(float)
    df["activity_stage_walking"] = np.where(asleep, 0.0, walking)
    df["activity_stage_sedentary"] = np.where(asleep, 1.0, 1.0 - walking)
    df["activity_stage_generic"] = 0.0
    df["activity_stage_running"] = 0.0
    df["activity_steps_per_min"] = steps
    df["activity_transitions"] = np.where(asleep, 0.0, 1.0 + (rng.random(n) < 0.3))
    df["activity_intensity_score"] = np.clip(steps / 60.0, 0, 3)
    df.attrs["label"] = label
    df.attrs["synthetic"] = True
    return df


def random_trace(seed: int, *, hours: float = 48.0) -> pd.DataFrame:
    """Random label, random anchor clock, random meal amplitudes (for property tests)."""
    rng = np.random.default_rng(10_000 + seed)
    label = LABELS[int(rng.integers(len(LABELS)))]
    start = pd.Timestamp("2026-01-05") + pd.Timedelta(minutes=BIN * int(rng.integers(0, 7 * STEPS_PER_DAY)))
    return make_trace(label, hours=hours, seed=seed, start=str(start))


def glucose_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep timestamp and glucose; every other channel becomes NaN (median-filled later)."""
    out = df[["timestamp_local", "cgm_glucose_mean"]].copy()
    return out
