"""Verify the vendored code and the slim model bundle before using them.

Part of the demo for SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel,
arXiv:2510.04386).

Checks every vendored file against vendor/VENDORED.json, the bundle against
artifacts/bundle.json, loads the bundle with weights_only=True, looks for
path-like strings, confirms scan_mode "chunked", rebuilds the model with
strict=True and counts its parameters. Prints the categorical labels (labels
only). Exits 1 on any mismatch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
EXPECTED_PARAMS = 558_898


def strings(o):
    if isinstance(o, dict):
        for k, x in o.items():
            yield str(k)
            yield from strings(x)
    elif isinstance(o, (list, tuple)):
        for x in o:
            yield from strings(x)
    elif isinstance(o, str):
        yield o


def main() -> int:
    import torch
    from ssmcgm.data.aireadi import AireadiFeatureSpec, AireadiPreprocessor
    from ssmcgm.models.aireadi_stream import AireadiStreamModel, AireadiStreamModelConfig

    ok = True
    vendored = json.loads((ROOT / "vendor/VENDORED.json").read_text())
    print("VENDORED.json modified:", vendored["modified"])
    ok &= vendored["modified"] is False
    for dest, meta in vendored["files"].items():
        match = hashlib.sha256((ROOT / dest).read_bytes()).hexdigest() == meta["sha256"]
        ok &= match
        print("MATCH   " if match else "MISMATCH", dest)

    info = json.loads((ROOT / "artifacts/bundle.json").read_text())
    sha = hashlib.sha256((ROOT / "artifacts/bundle.pt").read_bytes()).hexdigest()
    ok &= sha == info["sha256"]
    print("bundle sha256", "MATCH" if sha == info["sha256"] else "MISMATCH", sha)

    ck = torch.load(ROOT / "artifacts/bundle.pt", map_location="cpu", weights_only=True)
    print("top-level keys:", list(ck))
    paths = [s for s in strings({k: ck[k] for k in ("metadata", "provenance")})
             if re.search(r"(/ho" r"me/|/Us" r"ers/|/mn" r"t/|gs:" r"//)", s)]
    ok &= not paths
    print("path-like strings:", len(paths))
    md = ck["metadata"]
    ok &= md["model_config"]["scan_mode"] == "chunked"
    print("scan_mode:", md["model_config"]["scan_mode"])

    model = AireadiStreamModel(AireadiFeatureSpec(**md["feature_spec"]),
                               AireadiPreprocessor.from_jsonable(md["preprocessor"]),
                               AireadiStreamModelConfig(**md["model_config"]))
    print("load_state_dict(strict=True):", model.load_state_dict(ck["model_state_dict"], strict=True))
    n = sum(p.numel() for p in model.parameters())
    ok &= n == EXPECTED_PARAMS
    print("parameters:", n)

    print("\nstatic_category_maps (labels only):")
    for col, mp in md["preprocessor"]["static_category_maps"].items():
        print(f"  {col}: {sorted(mp, key=mp.get)}")
    gpu_libs = {m: importlib.util.find_spec(m) is not None for m in ("mamba_ssm", "triton")}
    print("\nGPU-only libraries installed:", gpu_libs)
    print("ALL CHECKS PASS:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
