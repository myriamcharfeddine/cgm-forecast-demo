"""Write demo/examples.json: three synthetic 24 hour glucose traces with profiles.

Part of the demo for SSM-CGM-Stream by Shakson Isaac (Isaac, Collin and Patel,
arXiv:2510.04386).

The glucose channel comes from scripts/demo_proto/synthetic.py (hand-set
physiology plus noise, no participant data). Each profile is a round, invented
set of values. Everything in the file is synthetic; edit or replace it freely.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo_proto.synthetic import make_trace  # noqa: E402

LABEL = "Synthetic data. Shows how the model runs, not how accurate it is."
EXAMPLES = [
    ("stable", "Stable day", "Daytime glucose near 105 mg/dL with small fluctuations.", 101,
     {"participants_age": 45, "bmi_baseline": 24.5, "hba1c_percent_baseline": 5.3,
      "participants_study_group": "healthy", "demo_sex_at_birth": "F"}),
    ("post_meal", "Post-meal rise", "A meal 30 minutes before the last reading; glucose is still rising.", 102,
     {"participants_age": 58, "bmi_baseline": 29.0, "hba1c_percent_baseline": 6.1,
      "participants_study_group": "pre_diabetes_lifestyle_controlled", "demo_sex_at_birth": "M"}),
    ("overnight", "Overnight stretch", "The last reading is at 03:00 during sleep.", 103,
     {"participants_age": 63, "bmi_baseline": 31.5, "hba1c_percent_baseline": 7.2,
      "participants_study_group": "oral_medication_and_or_non_insulin_injectable_medication_controlled",
      "demo_sex_at_birth": "F"}),
]


def main():
    out = []
    for key, title, description, seed, profile in EXAMPLES:
        tr = make_trace(key, hours=24, seed=seed)
        out.append({
            "id": key,
            "title": title,
            "description": description,
            "label": LABEL,
            "synthetic": True,
            "start": tr["timestamp_local"].iloc[0].isoformat(),
            "interval_minutes": 5,
            "glucose_mgdl": [float(v) for v in tr["cgm_glucose_mean"]],
            "profile": profile,
        })
    path = HERE.parent / "demo" / "examples.json"
    path.write_text(json.dumps({"label": LABEL, "examples": out}, indent=1) + "\n")
    print(f"wrote {path.relative_to(HERE.parent)}: " + ", ".join(f"{e['id']} ({len(e['glucose_mgdl'])} values)" for e in out))


if __name__ == "__main__":
    main()
