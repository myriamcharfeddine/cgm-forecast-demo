"""CPU smoke test: bundle -> model -> synthetic 48 h trace -> 60 minute forecast.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Synthetic input only. Calls encode_static, init_stream, scan_chunk and
decode_horizon explicitly, then adds the last observed glucose to the residual
output (target_transform = residual_current). Prints the 12 x 3 forecast and the
list of loaded top-level modules, so the import closure can be checked in a clean
environment.

Usage: python smoke_cpu.py --bundle bundle.pt [--ssmcgm-root DIR]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE.parent / "artifacts/bundle.pt"))
    ap.add_argument("--ssmcgm-root", default=str(HERE.parents[1]),
                    help="directory that contains the ssmcgm package (repo root or a vendored copy)")
    ap.add_argument("--label", default="post_meal")
    ap.add_argument("--warnings-as-errors", action="store_true")
    args = ap.parse_args()
    if args.warnings_as_errors:
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
    sys.path.insert(0, args.ssmcgm_root)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))

    import torch
    from demo.preprocess import build_model_inputs
    from demo_proto.synthetic import DEFAULT_PROFILE, make_trace
    from demo.model_io import build_model

    torch.set_num_threads(max(1, torch.get_num_threads()))
    ck = torch.load(args.bundle, map_location="cpu", weights_only=True)
    model = build_model(ck["metadata"], scan_mode="chunked")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    pre = ck["metadata"]["preprocessor"]

    trace = make_trace(args.label, hours=48, seed=7)
    x = build_model_inputs(trace, DEFAULT_PROFILE, pre)
    with torch.no_grad():
        sctx = model.encode_static(torch.as_tensor(x["static_cat"]), torch.as_tensor(x["static_cont"]))
        state = model.init_stream(sctx)
        state, out = model.scan_chunk(torch.as_tensor(x["dynamic"]).unsqueeze(0), sctx, state)
        raw = model.decode_horizon(out[:, -1], sctx,
                                   torch.as_tensor(x["time_future"]).unsqueeze(0),
                                   torch.as_tensor(x["scenario_values"]).unsqueeze(0),
                                   torch.as_tensor(x["scenario_mask"]).unsqueeze(0))
    pred = raw[0].numpy() + float(x["last_glucose"])
    print(f"python {sys.version.split()[0]} torch {torch.__version__}")
    print(f"synthetic trace '{args.label}', {len(trace)} bins, last glucose {float(x['last_glucose']):.0f} mg/dL")
    print("min   q10     q50     q90")
    for h in range(pred.shape[0]):
        print(f"{5 * (h + 1):3d}  {pred[h, 0]:6.1f}  {pred[h, 1]:6.1f}  {pred[h, 2]:6.1f}")
    import numpy as np
    assert np.isfinite(pred).all(), "non-finite forecast"
    mods = sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")})
    third_party = [m for m in mods if m not in sys.stdlib_module_names]
    print("loaded non-stdlib top-level modules:", " ".join(third_party))
    print("ssmcgm modules loaded:", " ".join(sorted(m for m in sys.modules if m.startswith("ssmcgm"))))
    banned = [m for m in ("mamba_ssm", "triton", "wandb", "pytorch_forecasting", "lightning",
                          "pytorch_lightning", "google") if m in mods]
    print("banned modules loaded:", banned or "none")
    return 1 if banned else 0


if __name__ == "__main__":
    sys.exit(main())
