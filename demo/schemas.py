"""Input contract v1 for the SSM-CGM-Stream glucose forecast demo.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). Research prototype, not medical advice.

Every rule mirrors a training condition of the model (5 minute bins, CGM gaps of
at most 30 minutes, an observed glucose at the forecast anchor) or a failure the
readiness audit measured (unknown labels fall on an untrained embedding, partial
profiles are worse than none, mmol/L values pass silently). Error messages are
plain English because the API returns them to people, not programs.
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

BIN_MINUTES = 5
MIN_VALUES = 72            # 6 hours
MAX_VALUES = 576           # 48 hours
MAX_NULL_RUN = 6           # 30 minutes, the CGM gap the training data interpolated
GLUCOSE_MIN, GLUCOSE_MAX = 40.0, 400.0
MMOL_MEDIAN_CUTOFF = 30.0

# Labels the model was trained on, from the bundle's static_category_maps
# (index 0, "__unknown__", is excluded because that embedding was never trained).
# predict.py checks these against the bundle at load time.
StudyGroup = Literal[
    "healthy",
    "insulin_dependent",
    "oral_medication_and_or_non_insulin_injectable_medication_controlled",
    "pre_diabetes_lifestyle_controlled",
]
Sex = Literal["F", "M"]
PROFILE_FIELDS = ("participants_age", "bmi_baseline", "hba1c_percent_baseline",
                  "participants_study_group", "demo_sex_at_birth")


def _error(kind: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(kind, message)


class Profile(BaseModel):
    """The five-field profile. All five are required, and nothing else is accepted."""

    model_config = ConfigDict(extra="forbid")

    participants_age: float = Field(ge=18, le=100, description="Age in years (18 to 100).")
    bmi_baseline: float = Field(ge=12, le=70, description="Body mass index in kg/m2 (12 to 70).")
    hba1c_percent_baseline: float = Field(ge=3.0, le=15.0, description="HbA1c in percent (3.0 to 15.0).")
    participants_study_group: StudyGroup = Field(description="Study group label used in training.")
    demo_sex_at_birth: Sex = Field(description="Sex at birth, F or M.")


class ForecastRequest(BaseModel):
    """One glucose history ending at the forecast anchor."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(description="Local wall-clock time of the first value, ISO 8601, on the 5 minute "
                                   "grid. Any UTC offset is ignored and the wall clock is kept.")
    interval_minutes: int = Field(default=BIN_MINUTES, description="Must be 5.")
    glucose_mgdl: List[Optional[float]] = Field(
        description="One value per 5 minutes in mg/dL, 72 to 576 values (6 to 48 hours). "
                    "null marks a missing reading.")
    profile: Optional[Profile] = Field(default=None, description="Optional five-field profile.")

    @field_validator("start")
    @classmethod
    def _check_start(cls, v: str) -> str:
        try:
            ts = datetime.fromisoformat(v)
        except ValueError:
            raise _error("start_format", "start must be an ISO 8601 time such as 2026-03-02T08:00:00.")
        if ts.second or ts.microsecond or ts.minute % BIN_MINUTES:
            raise _error("start_grid", "start must sit on the 5 minute grid (minutes divisible by 5, "
                                       "seconds 0), as the training data did.")
        return v

    @field_validator("interval_minutes")
    @classmethod
    def _check_interval(cls, v: int) -> int:
        if v != BIN_MINUTES:
            raise _error("interval", "interval_minutes must be 5. The model was trained on 5 minute bins.")
        return v

    @field_validator("glucose_mgdl")
    @classmethod
    def _check_glucose(cls, v: List[Optional[float]]) -> List[Optional[float]]:
        n = len(v)
        if n < MIN_VALUES:
            raise _error("too_short", f"glucose_mgdl has {n} values. At least {MIN_VALUES} are needed "
                                      "(6 hours at 5 minute spacing).")
        if n > MAX_VALUES:
            raise _error("too_long", f"glucose_mgdl has {n} values. Send the most recent 48 hours "
                                     f"({MAX_VALUES} values) instead.")
        present = [x for x in v if x is not None]
        if any(not math.isfinite(x) for x in present):
            raise _error("not_finite", "glucose_mgdl contains NaN or infinity. Use null for a missing reading.")
        if present and statistics.median(present) < MMOL_MEDIAN_CUTOFF:
            raise _error("mmol", "These values look like mmol/L. Send glucose in mg/dL "
                                 "(multiply mmol/L by 18).")
        bad = [x for x in present if not GLUCOSE_MIN <= x <= GLUCOSE_MAX]
        if bad:
            raise _error("out_of_range", f"{len(bad)} glucose value(s) fall outside 40 to 400 mg/dL.")
        if v[0] is None or v[-1] is None:
            raise _error("ends_missing", "The first and the last glucose value must be present. The last "
                                         "value is the starting point of the forecast.")
        run = longest = 0
        for x in v:
            run = run + 1 if x is None else 0
            longest = max(longest, run)
        if longest > MAX_NULL_RUN:
            raise _error("gap", f"glucose_mgdl has {longest} missing values in a row. At most "
                                f"{MAX_NULL_RUN} (30 minutes) are allowed, as in training.")
        return v


def wall_clock_start(start: str) -> datetime:
    """Parse ``start`` and drop any UTC offset, keeping the wall clock (as in training)."""
    return datetime.fromisoformat(start).replace(tzinfo=None)
