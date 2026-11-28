"""C5: CPU latency of one 48 h history scan plus one 12 step decode.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Synthetic input only. Reports p50 and p95 over 100 timed runs (after 5 warm-up
runs) at several thread counts, preprocessing time separately, peak RSS, and a
cold start measured in a fresh subprocess (interpreter start to first forecast).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cold_start(bundle, root):
    code = f"""
import time, sys; t0=time.perf_counter()
sys.path.insert(0, {root!r}); sys.path.insert(0, {str(HERE)!r}); sys.path.insert(0, {str(HERE.parent)!r})
import torch
t_import=time.perf_counter()
from demo.model_io import load, forecast
from demo.preprocess import build_model_inputs
from demo_proto.synthetic import make_trace, DEFAULT_PROFILE
model, md = load({bundle!r})
t_load=time.perf_counter()
p = forecast(model, build_model_inputs(make_trace('stable', hours=48, seed=1), DEFAULT_PROFILE, md['preprocessor']))
t_first=time.perf_counter()
print(t_import-t0, t_load-t_import, t_first-t_load)
"""
    t0 = time.perf_counter()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    wall = time.perf_counter() - t0
    imp, load, first = map(float, out[-3:])
    return {"process_wall_s": wall, "import_torch_s": imp, "load_bundle_and_build_s": load, "first_forecast_s": first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]))
    ap.add_argument("--threads", default="1,2,0", help="0 means torch default")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    import torch
    from demo.model_io import forecast, load
    from demo.preprocess import build_model_inputs
    from demo_proto.synthetic import DEFAULT_PROFILE, make_trace

    res = {"torch": torch.__version__, "python": sys.version.split()[0], "default_threads": torch.get_num_threads()}
    res["cold_start"] = cold_start(args.bundle, args.ssmcgm_root)
    model, md = load(args.bundle, scan_mode="chunked")
    trace = make_trace("post_meal", hours=48, seed=3)
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        x = build_model_inputs(trace, DEFAULT_PROFILE, md["preprocessor"])
        t.append((time.perf_counter() - t0) * 1e3)
    res["preprocess_ms_p50"] = float(np.median(t))
    default_threads = torch.get_num_threads()
    for th in [int(v) for v in args.threads.split(",")]:
        torch.set_num_threads(th or default_threads)
        for mode in ("chunked", "sequential"):
            for blk in model.temporal.blocks:
                blk.ssm.scan_mode = mode
            for _ in range(5):
                forecast(model, x)
            ts = []
            for _ in range(args.n if mode == "chunked" else 20):
                t0 = time.perf_counter()
                forecast(model, x)
                ts.append((time.perf_counter() - t0) * 1e3)
            res[f"{mode}_threads{th or default_threads}"] = {
                "n": len(ts), "p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
