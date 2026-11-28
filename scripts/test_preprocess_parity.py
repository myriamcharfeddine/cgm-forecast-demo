"""C7 (synthetic, ships): standalone preprocess.py vs the original ssmcgm pipeline.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Builds a synthetic panel for two fake participants (ids "SYN-A" and "SYN-B", not
id-shaped), injects the gap patterns the training rules care about (short CGM and
HR/RR gaps that get interpolated, a long CGM gap that splits a segment, missing
steps, a wholly missing optional channel, a leading CGM NaN), then runs the
original ``prepare_aireadi_panel`` + ``make_participant_streams`` with the
checkpoint preprocessor, and the standalone path on the same raw rows. Fails if
any tensor differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def synthetic_panel():
    import numpy as np
    import pandas as pd
    from demo_proto.synthetic import make_trace

    a = make_trace("stable", hours=130, seed=11, start="2026-02-02 06:00")
    b = make_trace("overnight", hours=130, seed=12, start="2026-02-09 21:35")
    # Short gaps (interpolated), within limits.
    a.loc[100:105, "cgm_glucose_mean"] = np.nan            # 6 bins, CGM limit
    a.loc[300:311, "heart_rate_mean"] = np.nan             # 12 bins, HR limit
    a.loc[400:410, "respiratory_rate_mean"] = np.nan
    a.loc[800:820, "activity_steps_per_min"] = np.nan      # 21 bins -> splits A (limit 12)
    a.loc[1000:1005, "activity_steps_per_min"] = np.nan    # short: filled with 0, no split
    a.loc[50:80, "stress_level_mean"] = np.nan             # not a core channel: median fill only
    a.loc[0, "cgm_glucose_mean"] = np.nan                  # leading NaN, not interpolated
    # Long CGM gap in b splits it into two segments, both longer than 49 h.
    b.loc[700:710, "cgm_glucose_mean"] = np.nan
    b["oxygen_saturation_mean"] = 92.0
    b.loc[::7, "oxygen_saturation_mean"] = np.nan
    a["participant_id"], b["participant_id"] = "SYN-A", "SYN-B"
    df = pd.concat([a, b], ignore_index=True)
    prof = {"SYN-A": {"participants_age": 47, "bmi_baseline": 31.2, "participants_study_group": "healthy",
                      "demo_sex_at_birth": "F", "demo_marital_status": "C51776", "med_metformin": 0},
            "SYN-B": {"participants_age": 68, "hba1c_percent_baseline": 7.4,
                      "participants_study_group": "insulin_dependent", "participants_clinical_site": "UW",
                      "demo_race_primary": "Not a training label", "med_insulin": 1}}
    for col in sorted({k for p in prof.values() for k in p}):
        df[col] = df["participant_id"].map(lambda pid: prof[pid].get(col, np.nan))
    return df, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]))
    args = ap.parse_args()
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    import pandas as pd
    import torch
    from demo import preprocess as pp
    from ssmcgm.data.aireadi import (AireadiFeatureSpec, AireadiPreprocessor, AireadiStreamSplit,
                                     infer_or_validate_schema, make_participant_streams, prepare_aireadi_panel)

    md = torch.load(args.bundle, map_location="cpu", weights_only=True)["metadata"]
    spec = AireadiFeatureSpec(**md["feature_spec"])
    pre = AireadiPreprocessor.from_jsonable(md["preprocessor"])
    raw, prof = synthetic_panel()
    schema = infer_or_validate_schema(raw)
    prepared = prepare_aireadi_panel(raw, schema, bin_minutes=5, clean_min_segment_hours=49)
    split = AireadiStreamSplit(mode="synthetic", participant_split={"SYN-A": "test", "SYN-B": "test"})
    streams = make_participant_streams(prepared, split, schema, feature_spec=spec, preprocessor=pre,
                                       splits=["test"], min_steps=spec.horizon_steps + 2)

    worst = {}
    for s in streams:
        rows = raw[(raw["participant_id"] == s.participant_id)
                   & raw["timestamp_local"].isin(pd.to_datetime(s.timestamps))].sort_values("timestamp_local")
        win = rows.drop(columns=["participant_id"]).reset_index(drop=True)
        errs = pp.validate_window(win)
        assert not errs, errs
        imp = pp.impute_like_training(win)
        tf = pp.time_features(imp["timestamp_local"])
        imp = pd.concat([imp, tf], axis=1)
        imp["predmeal_flag"] = 0.0
        stats = md["preprocessor"]["continuous_stats"]
        got = {
            "dynamic": pp.scale_frame(imp, md["preprocessor"]["dynamic_reals"], stats),
            "time_features": pp.scale_frame(imp, md["preprocessor"]["time_reals"], stats),
            "scenario_values": pp.scale_frame(imp, md["preprocessor"]["scenario_reals"], stats),
            "scenario_mask": pp.history_scenario_masks(imp, md["preprocessor"]["scenario_reals"]),
            "static_cont": pp.static_reals(prof[s.participant_id], md["preprocessor"]["static_reals"], stats),
            "static_cat": pp.static_cats(prof[s.participant_id], md["preprocessor"]["static_categoricals"],
                                         md["preprocessor"]["static_category_maps"]),
            "target": pd.to_numeric(imp["cgm_glucose_mean"]).to_numpy(dtype="float32"),
        }
        for k, v in got.items():
            ref = getattr(s, k).numpy()
            assert ref.shape == v.shape, (k, ref.shape, v.shape)
            both_nan = np.isnan(ref) & np.isnan(v) if v.dtype.kind == "f" else np.zeros(v.shape, bool)
            d = np.where(both_nan, 0.0, np.abs(ref.astype("float64") - v.astype("float64")))
            worst[k] = max(worst.get(k, 0.0), float(np.nanmax(d)) if d.size else 0.0)
            assert not np.isnan(d).any(), f"{k}: NaN mismatch"
    res = {"n_streams": len(streams), "steps": [s.n_steps for s in streams],
           "max_abs_diff": worst, "pass": all(v == 0.0 for v in worst.values())}
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
