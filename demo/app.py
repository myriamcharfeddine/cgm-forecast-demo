"""FastAPI service for the SSM-CGM-Stream glucose forecast demo.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). Research prototype, not medical advice, and it
never raises alerts.

Endpoints: GET /health, GET /v1/schema, GET /v1/examples, POST /v1/forecast,
and the one-page UI at GET / (files in demo/static).
The model is loaded once at startup. Request bodies are limited to 1 MB. Logs
hold request counts and latency only, never glucose values.

Run locally:  uvicorn demo.app:app --port 8000
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import predict
from .schemas import PROFILE_FIELDS, ForecastRequest

HERE = Path(__file__).resolve().parent
MAX_BODY_BYTES = 1_000_000
NOTICE = "Research forecast from a thesis model. Not medical advice. Not a hypoglycemia alert."
ATTRIBUTION = "SSM-CGM-Stream developed and adapted with Shakson Isaac (extension of the paper Isaac, Collin and Patel, arXiv:2510.04386)."

log = logging.getLogger("demo")
counts: Counter = Counter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = predict.load_model()
    app.state.examples = json.loads((HERE / "examples.json").read_text())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    log.info("model loaded, bundle sha256 %s", app.state.model.bundle_sha256)
    yield


app = FastAPI(title="SSM-CGM-Stream glucose forecast demo",
              description=f"{NOTICE} Architecture: {ATTRIBUTION}", version="1.0.0", lifespan=lifespan)


class BodySizeLimit:
    """Reject request bodies above MAX_BODY_BYTES (checks Content-Length and the streamed bytes)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and int(length) > MAX_BODY_BYTES:
            return await _too_large(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY_BYTES:
                raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await _too_large(send)


class _BodyTooLarge(Exception):
    pass


async def _too_large(send):
    body = json.dumps({"detail": "The request body is larger than 1 MB."}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


app.add_middleware(BodySizeLimit)


@app.middleware("http")
async def count_and_time(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    counts[(request.url.path, response.status_code)] += 1
    log.info("%s %s -> %d in %.1f ms (count %d)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t0) * 1e3, counts[(request.url.path, response.status_code)])
    return response


def _plain_messages(errors) -> list[str]:
    """Turn Pydantic errors into plain-English sentences (never echo the input values)."""
    out = []
    for err in errors:
        loc = [str(p) for p in err.get("loc", ()) if p != "body"]
        where = ".".join(loc)
        kind = err.get("type", "")
        if kind == "extra_forbidden":
            if loc and loc[0] == "profile":
                out.append(f"Unknown profile field '{loc[-1]}'. A profile has exactly these five fields: "
                           + ", ".join(PROFILE_FIELDS) + ".")
            else:
                out.append(f"Unknown field '{where}'. This demo accepts start, interval_minutes, "
                           "glucose_mgdl and profile only (no wearables, no scenarios).")
        elif kind == "missing":
            if loc and loc[0] == "profile":
                out.append(f"{where} is missing. A profile needs all five fields: " + ", ".join(PROFILE_FIELDS)
                           + ". Partial profiles are not accepted because they forecast worse than none.")
            else:
                out.append(f"{where} is required.")
        elif kind == "literal_error":
            expected = err.get("ctx", {}).get("expected", "")
            out.append(f"{where} must be exactly one of {expected} (labels used in training, case-sensitive).")
        elif kind in ("greater_than_equal", "less_than_equal"):
            out.append(f"{where} is outside the accepted range: {err['msg'].lower()}.")
        else:
            out.append(f"{where}: {err['msg']}" if where else err["msg"])
    return out


@app.exception_handler(RequestValidationError)
async def on_request_error(request: Request, exc: RequestValidationError):
    log.info("rejected request: %s", sorted({e.get("type", "") for e in exc.errors()}))
    return JSONResponse(status_code=422, content={"detail": _plain_messages(exc.errors())})


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health(request: Request):
    lm = request.app.state.model
    return {"status": "ok", "model_loaded": lm is not None, "bundle_sha256": lm.bundle_sha256,
            "parameters": sum(p.numel() for p in lm.model.parameters())}


@app.get("/v1/schema")
def schema():
    return {
        "notice": NOTICE,
        "request_schema": ForecastRequest.model_json_schema(),
        "rules": [
            "start: local wall-clock ISO 8601 time on the 5 minute grid; any UTC offset is ignored.",
            "interval_minutes: must be 5.",
            "glucose_mgdl: 72 to 576 values (6 to 48 hours), each null or 40 to 400 mg/dL; at most 6 nulls "
            "in a row; first and last value present; values that look like mmol/L are rejected.",
            "profile: optional; if given, exactly the five fields " + ", ".join(PROFILE_FIELDS) + ".",
            "No wearable or scenario inputs. All channels other than glucose are filled with training medians.",
        ],
    }


@app.get("/v1/examples")
def examples(request: Request):
    return request.app.state.examples


@app.post("/v1/forecast")
def post_forecast(req: ForecastRequest, request: Request):
    lm = request.app.state.model
    t0 = time.perf_counter()
    try:
        result = predict.forecast(req.glucose_mgdl, req.start,
                                  req.profile.model_dump() if req.profile else None,
                                  interval_minutes=req.interval_minutes, loaded=lm)
    except (ValidationError, ValueError) as exc:
        errors = exc.errors() if isinstance(exc, ValidationError) else [{"msg": str(exc)}]
        return JSONResponse(status_code=422, content={"detail": _plain_messages(errors)})
    rows = result["forecast"]
    log.info("forecast mode=%s history_hours=%.1f model_ms=%.1f", result["input_mode"],
             result["history_hours"], (time.perf_counter() - t0) * 1e3)
    return {
        "notice": NOTICE,
        "model_version": f"ssm-cgm-stream-epoch5-{lm.bundle_sha256[:12]}",
        "input_mode": result["input_mode"],
        "history_hours": result["history_hours"],
        "last_observed": result["last_observed"],
        "minutes": [r["minutes"] for r in rows],
        "timestamps": [r["timestamp"] for r in rows],
        "q10": [r["q10"] for r in rows],
        "q50": [r["q50"] for r in rows],
        "q90": [r["q90"] for r in rows],
        "persistence": [r["persistence"] for r in rows],
        "filled_channels": result["filled_channels"],
        "warnings": result["warnings"],
        "attribution": ATTRIBUTION,
    }
