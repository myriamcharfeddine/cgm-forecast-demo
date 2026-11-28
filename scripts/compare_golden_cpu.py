"""C6: compare CPU inference from the slim bundle with the GPU golden file.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Loads golden.npz (synthetic inputs and GPU mamba-kernel outputs), runs the same
inputs on CPU with scan_mode "chunked" and "sequential", and fails if any
forecast value differs by 0.05 mg/dL or more. Ships as a test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
THRESHOLD_MGDL = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--golden", default=str(HERE.parent / "artifacts/golden.npz"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]))
    args = ap.parse_args()
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    import torch
    from demo.model_io import load

    g = np.load(args.golden)
    meta = json.loads(str(g["meta"]))
    model, _ = load(args.bundle, scan_mode="chunked", device="cpu")
    t = {k: torch.as_tensor(g[k]) for k in ("dynamic", "time_future", "scenario_values", "scenario_mask",
                                            "static_cont", "static_cat", "last_glucose")}
    res = {"gpu": meta["gpu"], "gpu_torch": meta["torch"], "cpu_torch": torch.__version__,
           "n_cases": int(g["dynamic"].shape[0]), "threshold_mgdl": THRESHOLD_MGDL,
           "gpu_chunked_vs_mamba_max_abs_mgdl": meta["gpu_chunked_vs_mamba_max_abs_mgdl"]}
    for mode in ("chunked", "sequential"):
        for blk in model.temporal.blocks:
            blk.ssm.scan_mode = mode
        with torch.no_grad():
            sctx = model.encode_static(t["static_cat"], t["static_cont"])
            _, out = model.scan_chunk(t["dynamic"], sctx, model.init_stream(sctx))
            raw = model.decode_horizon(out[:, -1], sctx, t["time_future"], t["scenario_values"], t["scenario_mask"])
        pred = (raw + t["last_glucose"].view(-1, 1, 1)).numpy()
        d = np.abs(pred - g["pred_gpu"])
        res[f"cpu_{mode}_vs_gpu_mamba"] = {"max_abs_mgdl": float(d.max()), "mean_abs_mgdl": float(d.mean()),
                                           "h_last_max_abs": float(np.abs(out[:, -1].numpy() - g["h_last_gpu"]).max())}
    worst = max(res["cpu_chunked_vs_gpu_mamba"]["max_abs_mgdl"], res["cpu_sequential_vs_gpu_mamba"]["max_abs_mgdl"])
    res["pass"] = bool(worst < THRESHOLD_MGDL)
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
