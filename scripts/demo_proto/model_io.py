"""Load SSM-CGM-Stream from a checkpoint or slim bundle, and run one forecast.

Wraps SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Only the inference subset of ``ssmcgm`` is imported (``data.aireadi`` spec and
preprocessor classes, ``models.aireadi_stream``, ``stream.*``). The output is a
residual on the last observed glucose (``target_transform = residual_current``),
so the forecast in mg/dL is ``last_glucose + model output``, exactly as in
``evaluate_aireadi_streams``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

import numpy as np
import torch


def build_model(metadata: dict, *, scan_mode: Optional[str] = None):
    from ssmcgm.data.aireadi import AireadiFeatureSpec, AireadiPreprocessor
    from ssmcgm.models.aireadi_stream import AireadiStreamModel, AireadiStreamModelConfig

    spec = AireadiFeatureSpec(**metadata["feature_spec"])
    pre = AireadiPreprocessor.from_jsonable(metadata["preprocessor"])
    cfg = AireadiStreamModelConfig(**metadata["model_config"])
    if scan_mode is not None:
        cfg = replace(cfg, scan_mode=scan_mode)
    return AireadiStreamModel(spec, pre, cfg)


def load(path, *, scan_mode: Optional[str] = "chunked", device: str = "cpu"):
    """Load a full checkpoint or a slim bundle (both have the same two keys we use)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["metadata"], scan_mode=scan_mode)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.to(device).eval(), ck["metadata"]


@torch.no_grad()
def forecast(model, inputs: Dict[str, np.ndarray], *, device: str = "cpu",
             return_state: bool = False):
    """One history scan from the static initial state, then one 12 step decode.

    Returns ``(H, 3)`` mg/dL quantiles (q10, q50, q90), unsorted, as the model emits.
    """
    dev = torch.device(device)
    dyn = torch.as_tensor(inputs["dynamic"], device=dev).unsqueeze(0)
    tim = torch.as_tensor(inputs["time_future"], device=dev).unsqueeze(0)
    scn = torch.as_tensor(inputs["scenario_values"], device=dev).unsqueeze(0)
    msk = torch.as_tensor(inputs["scenario_mask"], device=dev).unsqueeze(0)
    scat = torch.as_tensor(inputs["static_cat"], device=dev)
    scont = torch.as_tensor(inputs["static_cont"], device=dev)
    sctx = model.encode_static(scat, scont)
    state = model.init_stream(sctx)
    state, out = model.scan_chunk(dyn, sctx, state)        # returns (state, out), not just state
    raw = model.decode_horizon(out[:, -1], sctx, tim, scn, msk)   # (1, H, Q) residual
    pred = (raw[0] + float(inputs["last_glucose"])).cpu().numpy()
    return (pred, state) if return_state else pred
