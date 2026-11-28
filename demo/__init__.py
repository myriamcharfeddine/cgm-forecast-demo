"""Glucose forecast demo built on SSM-CGM-Stream.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). The model code lives unchanged in ``vendor/ssmcgm``;
this package only wraps it. Research prototype, not medical advice.
"""

import sys
from pathlib import Path

# Make the vendored, unmodified ssmcgm package importable as ``ssmcgm``.
_VENDOR = Path(__file__).resolve().parents[1] / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))
