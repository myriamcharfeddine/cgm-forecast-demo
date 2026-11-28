"""Run the audited check scripts and assert their results.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). All inputs are synthetic.

Each script runs in a subprocess with only the vendored ssmcgm on its path, as
in the readiness audit, and prints JSON that the tests read.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_script(name, *args):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / name), "--ssmcgm-root", str(ROOT / "vendor"), *args],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout[out.stdout.index("{"):])


def test_preprocessing_parity_is_exact():
    res = run_script("test_preprocess_parity.py")
    assert res["pass"]
    assert all(v == 0.0 for v in res["max_abs_diff"].values()), res["max_abs_diff"]


def test_chunked_and_sequential_scans_agree():
    res = run_script("check_scan_equivalence.py", "--n-traces", "3")
    assert res["C4_chunked_vs_sequential_max_abs_mgdl"] < 1e-4


def test_step_by_step_streaming_matches_scan():
    res = run_script("check_scan_equivalence.py", "--n-traces", "3")
    assert res["D_update_stream_vs_scan_max"]["forecast_mgdl"] < 1e-4


def test_raw_quantiles_are_finite_and_ordered_on_synthetic_windows():
    res = run_script("check_quantiles_synthetic.py", "--n-traces", "25")
    for mode in ("full", "glucose_only"):
        assert res[mode]["all_finite"]
        assert res[mode]["windows_with_any_crossing"] == 0


def test_cpu_matches_gpu_golden_file_within_005_mgdl():
    # 0.05 mg/dL is the synthetic GPU vs CPU bound. On real data the bound is 0.1 mg/dL.
    res = run_script("compare_golden_cpu.py")
    assert res["pass"] and res["threshold_mgdl"] == 0.05
