"""C4 and D: scan backends agree on CPU, and step-by-step streaming equals a scan.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Synthetic inputs only. For each trace (fixed seeds):

* C4: forecast with scan_mode="chunked" vs "sequential" (float32), max |diff| mg/dL.
  A float64 sequential run is the reference, to show both are within rounding.
* D: update_stream one bin at a time from init_stream vs one scan_chunk over the
  same window: max |diff| of final layer states, conv states, last output and the
  decoded forecast.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def set_scan_mode(model, mode):
    for blk in model.temporal.blocks:
        blk.ssm.scan_mode = mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]))
    ap.add_argument("--n-traces", type=int, default=20)
    args = ap.parse_args()
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import copy

    import numpy as np
    import torch
    from demo.model_io import forecast, load
    from demo.preprocess import build_model_inputs
    from demo_proto.synthetic import DEFAULT_PROFILE, make_trace, random_trace

    model, md = load(args.bundle, scan_mode="chunked")
    pre = md["preprocessor"]
    m64 = copy.deepcopy(model).double()
    set_scan_mode(m64, "sequential")

    traces = [make_trace("stable", hours=48, seed=1234)] + [random_trace(s) for s in range(args.n_traces - 1)]
    c4, c4_ref, d_rows = [], [], []
    for tr in traces:
        x = build_model_inputs(tr, DEFAULT_PROFILE, pre)
        set_scan_mode(model, "chunked")
        p_chunk = forecast(model, x)
        set_scan_mode(model, "sequential")
        p_seq = forecast(model, x)
        x64 = {k: (v.astype("float64") if isinstance(v, np.ndarray) and v.dtype == np.float32 else v)
               for k, v in x.items()}
        p64 = forecast(m64, x64)
        c4.append(float(np.abs(p_chunk - p_seq).max()))
        c4_ref.append(max(float(np.abs(p_chunk - p64).max()), float(np.abs(p_seq - p64).max())))

        # D: update_stream vs scan_chunk (chunked backend for the scan).
        set_scan_mode(model, "chunked")
        with torch.no_grad():
            dyn = torch.as_tensor(x["dynamic"])
            sctx = model.encode_static(torch.as_tensor(x["static_cat"]), torch.as_tensor(x["static_cont"]))
            s_scan, out = model.scan_chunk(dyn.unsqueeze(0), sctx, model.init_stream(sctx))
            s_step = model.init_stream(sctx)
            for t in range(dyn.shape[0]):
                s_step = model.update_stream(s_step, dyn[t])
            dec = lambda h: model.decode_horizon(h, sctx, torch.as_tensor(x["time_future"]).unsqueeze(0),
                                                 torch.as_tensor(x["scenario_values"]).unsqueeze(0),
                                                 torch.as_tensor(x["scenario_mask"]).unsqueeze(0))
            f_scan = dec(out[:, -1])
            f_step = dec(s_step.last_output)
        d_rows.append({
            "layer_state": max(float((a - b).abs().max()) for a, b in zip(s_scan.layer_states, s_step.layer_states)),
            "layer_state_rel": max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(s_scan.layer_states, s_step.layer_states)),
            "conv_state": max(float((a - b).abs().max()) for a, b in zip(s_scan.conv_states, s_step.conv_states)),
            "last_output": float((s_scan.last_output - s_step.last_output).abs().max()),
            "forecast_mgdl": float((f_scan - f_step).abs().max()),
            "step_counter_equal": s_scan.step == s_step.step,
        })

    res = {
        "n_traces": len(traces),
        "C4_chunked_vs_sequential_max_abs_mgdl": max(c4),
        "C4_first_trace_fixed_seed_mgdl": c4[0],
        "C4_threshold": 1e-4,
        "C4_pass": max(c4) < 1e-4,
        "fp64_reference_max_abs_mgdl": max(c4_ref),
        "D_update_stream_vs_scan_max": {k: (max(r[k] for r in d_rows) if k != "step_counter_equal"
                                            else all(r[k] for r in d_rows)) for k in d_rows[0]},
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
