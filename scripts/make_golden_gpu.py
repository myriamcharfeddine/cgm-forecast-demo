"""C6: build a GPU golden file with the thesis inference path (synthetic only).

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Builds fixed-seed synthetic inputs (labelled and random 48 h traces with the
synthetic profile), runs them on CUDA with the checkpoint's original
model_config (scan_mode="mamba", i.e. mamba_ssm's mamba_chunk_scan_combined,
fp32, no autocast, as in evaluate_stream_aireadi.py), and saves inputs and outputs
to golden.npz. Nothing in the file comes from AI-READI, so it can ship as a
test fixture.

Requires a CUDA GPU with mamba_ssm installed. Run from the repo root:
    python demo_audit/scripts/make_golden_gpu.py --ckpt experiments_outputs/model/best_model_checkpoint.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE.parents[1] / "experiments_outputs/model/best_model_checkpoint.pt"))
    ap.add_argument("--out", default=str(HERE.parent / "artifacts/golden.npz"))
    ap.add_argument("--n-random", type=int, default=13)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("BLOCKED: no CUDA device")
    import ssmcgm.stream.ssm as ssm_mod
    if not ssm_mod._HAS_MAMBA_CHUNK:
        raise SystemExit("BLOCKED: mamba_ssm.mamba_chunk_scan_combined not importable")
    from demo.model_io import build_model
    from demo.preprocess import build_model_inputs
    from demo_proto.synthetic import DEFAULT_PROFILE, LABELS, make_trace, random_trace

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    md = ck["metadata"]
    assert md["model_config"]["scan_mode"] == "mamba"
    model = build_model(md, scan_mode=None)            # original config, untouched
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model = model.cuda().eval()

    traces = [make_trace(l, hours=48, seed=100 + i) for i, l in enumerate(LABELS)]
    traces += [random_trace(500 + s) for s in range(args.n_random)]
    xs = [build_model_inputs(t, DEFAULT_PROFILE, md["preprocessor"]) for t in traces]
    stack = lambda k: np.stack([x[k] for x in xs])
    inputs = {k: stack(k) for k in ("dynamic", "time_future", "scenario_values", "scenario_mask",
                                    "static_cont", "static_cat")}
    inputs["last_glucose"] = np.asarray([x["last_glucose"] for x in xs], dtype="float32")

    dev = torch.device("cuda")
    t = {k: torch.as_tensor(v, device=dev) for k, v in inputs.items()}
    with torch.no_grad():
        sctx = model.encode_static(t["static_cat"], t["static_cont"])
        state, out = model.scan_chunk(t["dynamic"], sctx, model.init_stream(sctx))
        raw = model.decode_horizon(out[:, -1], sctx, t["time_future"], t["scenario_values"], t["scenario_mask"])
        pred = raw + t["last_glucose"].view(-1, 1, 1)
        # Same GPU, pure-PyTorch chunked backend, to separate kernel and device effects.
        for blk in model.temporal.blocks:
            blk.ssm.scan_mode = "chunked"
        _, out_c = model.scan_chunk(t["dynamic"], sctx, model.init_stream(sctx))
        pred_c = model.decode_horizon(out_c[:, -1], sctx, t["time_future"], t["scenario_values"],
                                      t["scenario_mask"]) + t["last_glucose"].view(-1, 1, 1)
    meta = {
        "architecture": "SSM-CGM-Stream (Isaac, Collin and Patel, arXiv:2510.04386)",
        "synthetic_only": True,
        "labels": list(LABELS) + ["random"] * args.n_random,
        "scan_mode": "mamba", "dtype": "float32",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "gpu_chunked_vs_mamba_max_abs_mgdl": float((pred_c - pred).abs().max()),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **inputs, pred_gpu=pred.cpu().numpy(), raw_gpu=raw.cpu().numpy(),
                        h_last_gpu=out[:, -1].cpu().numpy(), meta=json.dumps(meta))
    print(json.dumps({**meta, "file": str(out_path.name), "n_cases": len(xs),
                      "bytes": out_path.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
