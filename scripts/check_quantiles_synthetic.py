"""C8 and F: finiteness and quantile ordering on synthetic windows.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Synthetic inputs only (ships as a test). 200 random traces, each decoded at 4
anchors (the end of the window and 3, 6 and 12 hours earlier, one scan per trace),
in two input modes: full synthetic channels and glucose only (rest at train
median). Counts non-finite outputs and windows where q10 > q50 or q50 > q90, and
the mean change that sorting along the quantile axis would make.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]))
    ap.add_argument("--n-traces", type=int, default=200)
    args = ap.parse_args()
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    import pandas as pd
    import torch
    from demo.model_io import load
    from demo.preprocess import build_model_inputs, scale_frame, time_features
    from demo_proto.synthetic import DEFAULT_PROFILE, glucose_only, random_trace

    model, md = load(args.bundle, scan_mode="chunked")
    pre = md["preprocessor"]
    offsets = [0, 36, 72, 144]     # bins before the window end
    out = {}
    for mode in ("full", "glucose_only"):
        preds = []
        for s in range(args.n_traces):
            tr = random_trace(s)
            win = tr if mode == "full" else glucose_only(tr)
            x = build_model_inputs(win, DEFAULT_PROFILE, pre)
            ts = pd.to_datetime(win["timestamp_local"]).reset_index(drop=True)
            glucose = pd.to_numeric(win["cgm_glucose_mean"]).to_numpy()
            with torch.no_grad():
                sctx = model.encode_static(torch.as_tensor(x["static_cat"]), torch.as_tensor(x["static_cont"]))
                _, h = model.scan_chunk(torch.as_tensor(x["dynamic"]).unsqueeze(0), sctx, model.init_stream(sctx))
                for off in offsets:
                    a = len(win) - 1 - off
                    fut = pd.Series([ts[a] + pd.Timedelta(minutes=5 * (k + 1)) for k in range(12)])
                    tim = torch.as_tensor(scale_frame(time_features(fut), pre["time_reals"], pre["continuous_stats"]))
                    raw = model.decode_horizon(h[:, a], sctx, tim.unsqueeze(0),
                                               torch.as_tensor(x["scenario_values"]).unsqueeze(0),
                                               torch.as_tensor(x["scenario_mask"]).unsqueeze(0))
                    preds.append(raw[0].numpy() + glucose[a])
        P = np.stack(preds)                       # (windows, 12, 3)
        cross_lo = P[..., 0] > P[..., 1]
        cross_hi = P[..., 1] > P[..., 2]
        any_cross = (cross_lo | cross_hi)
        S = np.sort(P, axis=-1)
        out[mode] = {
            "n_windows": int(P.shape[0]),
            "all_finite": bool(np.isfinite(P).all()),
            "windows_with_any_crossing": int(any_cross.any(axis=1).sum()),
            "cells_crossing_fraction": float(any_cross.mean()),
            "max_crossing_mgdl": float(np.maximum(P[..., 0] - P[..., 1], P[..., 1] - P[..., 2]).clip(min=0).max()),
            "sort_changes_any_value": bool((S != P).any()),
            "min_interval_width_mgdl": float((P[..., 2] - P[..., 0]).min()),
            "median_interval_width_60min_mgdl": float(np.median(P[:, 11, 2] - P[:, 11, 0])),
            "q50_range_mgdl": [float(P[..., 1].min()), float(P[..., 1].max())],
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
