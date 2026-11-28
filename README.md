# Glucose forecast demo (SSM-CGM-Stream)

![CI](https://github.com/myriamcharfeddine/cgm-forecast-demo/actions/workflows/ci.yml/badge.svg)

This repository is private and shared with reviewers only. Do not redistribute it.

A small web demo of a 60 minute glucose forecaster from a master's thesis. You pick a synthetic example or upload a CSV of continuous glucose monitor (CGM) readings, optionally give a five-field profile, and get a forecast band (q10, q50, q90) next to a persistence baseline. A FastAPI service runs the model on CPU from a slim copy of the trained checkpoint, and the whole demo ships as one Docker image.

**Research forecast from a thesis model. Not medical advice. Not a hypoglycemia alert.** The demo never raises alerts and does not mark predicted lows.

The forecasting architecture is **SSM-CGM-Stream by Shakson Isaac** (Isaac, Collin and Patel, arXiv:2510.04386), developed at Harvard University. The model code in `vendor/ssmcgm/` is copied unchanged and remains under the Harvard licence in `LICENSE`. See `NOTICE.md`.

![The demo page with the post-meal example (synthetic data)](docs/screenshot.png)

Also at 1024 px wide (`docs/screenshot_tablet.png`) and 390 px phone width (`docs/screenshot_phone.png`).

## Quickstart

With Docker (the image uses CPU-only PyTorch):

```bash
docker build -t cgm-forecast-demo .
docker run --rm -p 127.0.0.1:8000:8000 cgm-forecast-demo
# open http://localhost:8000
```

Without Docker (Python 3.11):

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn demo.app:app --port 8000
.venv/bin/python -m pytest -q          # run the tests
```

## API

| Endpoint | What it returns |
|---|---|
| `GET /` | The one-page UI |
| `GET /health` | Model loaded, bundle sha256, parameter count |
| `GET /v1/schema` | The request schema and the rules below |
| `GET /v1/examples` | The three synthetic examples |
| `POST /v1/forecast` | The forecast |
| `GET /docs` | Interactive API documentation |

Example call, using the first synthetic example:

```bash
curl -s http://localhost:8000/v1/examples \
  | python3 -c "import json,sys; e=json.load(sys.stdin)['examples'][0]; print(json.dumps({k: e[k] for k in ('start','glucose_mgdl','profile')}))" \
  | curl -s -X POST http://localhost:8000/v1/forecast -H 'content-type: application/json' --data @-
```

The response holds `timestamps`, `q10`, `q50`, `q90`, `persistence` (12 values each, 5 to 60 minutes ahead), `last_observed`, `filled_channels`, `input_mode`, `history_hours`, `warnings`, `model_version` and a `notice`. Invalid requests get HTTP 422 with plain-English reasons, and bodies above 1 MB get HTTP 413.

## Input contract v1

```json
{
  "start": "2026-03-02T08:00:00",
  "interval_minutes": 5,
  "glucose_mgdl": [104, 106, null, 108, "..."],
  "profile": {
    "participants_age": 55,
    "bmi_baseline": 27.0,
    "hba1c_percent_baseline": 5.6,
    "participants_study_group": "healthy",
    "demo_sex_at_birth": "F"
  }
}
```

- `start`: local wall-clock time of the first value, ISO 8601, on the 5 minute grid (seconds 0, minutes divisible by 5). Any UTC offset is ignored and the wall clock is kept, as in training.
- `interval_minutes`: must be 5.
- `glucose_mgdl`: 72 to 576 values (6 to 48 hours), one per 5 minutes. Longer input is rejected with a request to send the most recent 48 hours. Each value is `null` or 40 to 400 mg/dL. At most 6 nulls in a row (30 minutes, the gap the training data interpolated). The first and last values must be present; the last value is the forecast's starting point. If the median is below 30 the values look like mmol/L and are rejected.
- `profile`: optional. If present it has exactly the five fields above, all required, nothing else. Bounds: age 18 to 100, BMI 12 to 70, HbA1c 3.0 to 15.0 percent. `participants_study_group` is one of `healthy`, `pre_diabetes_lifestyle_controlled`, `oral_medication_and_or_non_insulin_injectable_medication_controlled`, `insulin_dependent`, and `demo_sex_at_birth` is `F` or `M` (the labels used in training, case-sensitive). A value more than 3 standard deviations from the training mean is accepted with a warning.
- There is no wearable input and no scenario input. Unknown fields are rejected.

What the service does: it fills every channel other than glucose with its training median (the list comes back as `filled_channels`), interpolates short glucose gaps as in training, scans the history once from the model's static initial state, adds the last observed glucose to the predicted residual, and sorts the three quantiles so that q10 <= q50 <= q90.

Choosing an example runs the forecast straight away. After an upload or a profile edit, press Forecast. The chart opens on the last 6 hours plus the forecast; double-click it to see the whole history. The page never colours or flags any glucose value.

CSV upload in the UI: columns `timestamp,glucose_mgdl`, timestamps on the 5 minute grid. The most recent 24 hours are used by default (6, 12 or 48 can be chosen). Missing rows become nulls.

## Input modes and measured accuracy

Measured on AI-READI held-out participants (test split, forecast-only decoder):

| Input mode | MAE (mg/dL) | 60 min MAE | 80% band coverage |
|---|---|---|---|
| Glucose only, no profile | 10.61 | 15.34 | 0.739 |
| Glucose + five-field profile | 10.42 | 14.95 | 0.777 |
| Full inputs (all wearables, full profile), for reference only | 10.07 | 14.52 | 0.792 |
| Persistence baseline | 11.71 | 17.02 | not applicable |

The demo offers three modes:

1. **Synthetic examples.** Three labelled 24 hour traces (stable day, post-meal rise, overnight). Synthetic data. Shows how the model runs, not how accurate it is.
2. **Glucose + five-field profile** (recommended).
3. **Glucose only.** The 80% band is too narrow in this mode: on held-out data it contained the measured value about 74% of the time, and the response says so.

History length with full inputs (test split): MAE 9.91 with 6 hours, 9.74 with 24 hours and 9.73 with 48 hours of history. This is why the demo needs at least 6 hours and recommends 24.

The thesis Table 4.1 reports MAE 10.02, 60 min MAE 14.43 and 79.3% coverage. Those three figures are from the **validation split**, not the test split, so the demo does not use them.

## Limitations

- **Every channel except glucose is filled with its training median.** To the model this reads as a wearer who sat perfectly still all day. Measured cost: MAE 10.07 with full inputs against 10.34 glucose-only with the full profile.
- **History under 6 hours is not supported.**
- **The examples are synthetic.** They show the pipeline, not accuracy.
- **A profile with only age and study group forecasts worse than no profile**, so partial profiles are not accepted.
- **Research cohort only.** The model was trained and tested on AI-READI and is not clinically validated.
- **It does not detect lows.** Measured hypoglycemia recall is 0.23 overall and 0.04 at 60 minutes.

## Model card

**Model:** SSM-CGM-Stream (Isaac, Collin and Patel, arXiv:2510.04386), the stateful streaming forecaster trained in the thesis on AI-READI, 558,898 parameters. The demo runs a slim bundle (`artifacts/bundle.pt`: weights, feature spec, preprocessing statistics and model config; no optimizer state, no paths) with the pure PyTorch `chunked` scan on CPU.

**What it does**

- A streaming Mamba-2 forecaster that generalizes to unseen participants with no per-participant retraining.
- A static profile conditions the first forecast.
- The 80% band is calibrated at the population level: about 79% on held-out data with full inputs, 78% with a profile, and 74% without one (too narrow).
- It beats persistence overall and at 60 minutes in every mode in the table above. Per-horizon results were measured for full inputs and for glucose only without a profile, and there it beats persistence at every horizon.

**What it does not do**

- It is a passive forecaster only.
- The meal pathway cannot be identified in AI-READI, which has no meal logs, so no meal scenario is offered and the demo makes no meal-detection claim.
- The exercise-aware decoder is a separate retrained model and is not part of this demo.
- Environmental exposure adds no forecasting value.
- Proxy scenario inputs change the forecast by less than 0.01 mg/dL on average, so this demo does not show them. They are proxy scenarios, not causal effects.

**Numerical checks** (run by `pytest`):

- The standalone preprocessing matches the original pipeline exactly.
- The CPU scan matches a GPU golden file made with the thesis kernel within 0.05 mg/dL on synthetic inputs. On real data the bound is 0.1 mg/dL.

## CI

GitHub Actions runs `.github/workflows/ci.yml` on every push to `main`, on pull requests and on demand. It has three jobs, uses no secrets, has read-only permissions, and pushes or uploads nothing:

- **Leak check** runs `scripts/check_public_tree.py`, the same check as the git hook. Any finding fails the run.
- **Tests** installs the dependencies exactly as the Dockerfile does (CPU-only torch, the pinned requirements) and runs the pytest suite.
- **Docker** builds the image without pushing it, starts the container, waits for `/health`, sends the first synthetic example to `/v1/forecast`, and checks the response shape. The container is always removed afterwards.

The same checks locally:

```bash
python scripts/check_public_tree.py --root .
python -m pytest -ra -q
docker build -t cgm-forecast-demo:ci .
```

The repository is private, so the CI badge only shows for signed-in reviewers with access.

## Repository layout

| Path | Contents |
|---|---|
| `demo/` | `app.py` (FastAPI), `predict.py` (forecast function), `schemas.py` (input contract), `preprocess.py` and `model_io.py` (audited, unchanged logic), `examples.json`, `static/` (UI) |
| `vendor/ssmcgm/` | Unchanged inference subset of SSM-CGM, with sha256 in `vendor/VENDORED.json` |
| `artifacts/` | `bundle.pt` and `bundle.json`; `golden.npz` (synthetic GPU outputs for the parity test) |
| `scripts/` | Verification and synthetic check scripts, the example generator, the leak checker |
| `tests/` | pytest suite |

## Data protection

This repository contains no AI-READI data. Every file must be on the allowlist in `PUBLIC_FILES.txt`. `scripts/check_public_tree.py` rejects:

- unlisted files, and data files without an exact allowlist entry;
- files above 10 MB;
- absolute paths;
- participant-id-shaped tokens near participant words;
- raw-panel column names.

The git hook in `.githooks/` runs it on every commit. Enable it with `git config core.hooksPath .githooks`.

## Attribution

SSM-CGM-Stream is by Shakson Isaac, Yentl Collin and Chirag Patel (Harvard University), arXiv:2510.04386. The demo wraps their architecture for a master's thesis. Licence: `LICENSE` (Harvard, academic and non-commercial research use). Permission record: `NOTICE.md`.
