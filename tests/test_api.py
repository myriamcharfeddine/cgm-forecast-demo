"""API tests for the SSM-CGM-Stream glucose forecast demo.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). All inputs are synthetic.

The rejection cases are the ones the readiness audit found the original code
would accept silently (demo_audit/scripts/check_request_shape.py).
"""

import pytest


def post(client, body):
    return client.post("/v1/forecast", json=body)


def assert_rejected(resp, *words):
    assert resp.status_code == 422, resp.text
    text = " ".join(resp.json()["detail"]).lower()
    for w in words:
        assert w.lower() in text, text


# Happy paths ---------------------------------------------------------------

def test_health_reports_model_and_bundle(client):
    r = client.get("/health").json()
    assert r["model_loaded"] and len(r["bundle_sha256"]) == 64 and r["parameters"] == 558_898


def test_page_schema_and_examples_are_served(client):
    assert "Not a hypoglycemia alert" in client.get("/").text
    assert client.get("/v1/schema").status_code == 200
    ex = client.get("/v1/examples").json()
    assert {e["id"] for e in ex["examples"]} == {"stable", "post_meal", "overnight"}
    assert all(e["synthetic"] and len(e["glucose_mgdl"]) == 288 for e in ex["examples"])


@pytest.mark.parametrize("with_profile", [True, False])
def test_every_example_gives_ordered_finite_forecast(client, examples, with_profile):
    for e in examples:
        body = {"start": e["start"], "glucose_mgdl": e["glucose_mgdl"]}
        if with_profile:
            body["profile"] = e["profile"]
        r = post(client, body)
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["input_mode"] == ("glucose_plus_profile" if with_profile else "glucose_only")
        assert len(d["q50"]) == 12 and d["minutes"] == list(range(5, 65, 5))
        for lo, mid, hi in zip(d["q10"], d["q50"], d["q90"]):
            assert lo <= mid <= hi
        assert len(d["filled_channels"]) == 38 and "cgm_glucose_mean" not in d["filled_channels"]
        assert d["persistence"] == [d["last_observed"]["glucose_mgdl"]] * 12
        assert d["notice"].startswith("Research forecast")


def test_no_profile_adds_coverage_warning(client, request_body):
    request_body.pop("profile")
    d = post(client, request_body).json()
    assert d["warnings"] == ["Without a profile the 80% band is too narrow. On held-out data it contained "
                             "the measured value about 74% of the time."]


def test_same_input_gives_same_output(client, request_body):
    a, b = post(client, request_body).json(), post(client, request_body).json()
    assert a == b


def test_utc_offset_is_ignored(client, request_body):
    plain = post(client, request_body).json()
    request_body["start"] += "+01:00"
    assert post(client, request_body).json()["q50"] == plain["q50"]


def test_history_limits_are_inclusive(client, request_body):
    request_body["glucose_mgdl"] = request_body["glucose_mgdl"][-72:]
    request_body["start"] = "2026-03-04T07:35:00"
    assert post(client, request_body).status_code == 200


def test_far_from_training_profile_gets_soft_warning(client, request_body):
    request_body["profile"]["bmi_baseline"] = 69
    d = post(client, request_body).json()
    assert any("bmi_baseline" in w for w in d["warnings"])


# Rejections ------------------------------------------------------------------

def test_rejects_unknown_profile_key(client, request_body):
    request_body["profile"]["age"] = 70
    assert_rejected(post(client, request_body), "unknown profile field 'age'")


def test_rejects_case_mismatched_label(client, request_body):
    request_body["profile"]["participants_study_group"] = "Healthy"
    assert_rejected(post(client, request_body), "participants_study_group", "case-sensitive")


def test_rejects_partial_profile(client, request_body):
    request_body["profile"] = {"participants_age": 55, "participants_study_group": "healthy"}
    assert_rejected(post(client, request_body), "bmi_baseline is missing", "partial profiles")


def test_rejects_mmol_values(client, request_body):
    request_body["glucose_mgdl"] = [v / 18 for v in request_body["glucose_mgdl"]]
    assert_rejected(post(client, request_body), "mmol/l")


def test_rejects_missing_last_glucose(client, request_body):
    request_body["glucose_mgdl"][-1] = None
    assert_rejected(post(client, request_body), "last glucose value must be present")


def test_rejects_missing_first_glucose(client, request_body):
    request_body["glucose_mgdl"][0] = None
    assert_rejected(post(client, request_body), "first and the last")


def test_rejects_gap_above_six_values(client, request_body):
    request_body["glucose_mgdl"][100:107] = [None] * 7
    assert_rejected(post(client, request_body), "7 missing values in a row")


def test_accepts_gap_of_six_values(client, request_body):
    request_body["glucose_mgdl"][100:106] = [None] * 6
    assert post(client, request_body).status_code == 200


def test_rejects_wrong_interval(client, request_body):
    request_body["interval_minutes"] = 15
    assert_rejected(post(client, request_body), "interval_minutes must be 5")


def test_rejects_off_grid_start(client, request_body):
    request_body["start"] = "2026-03-03T13:37:00"
    assert_rejected(post(client, request_body), "5 minute grid")


def test_rejects_too_short(client, request_body):
    request_body["glucose_mgdl"] = request_body["glucose_mgdl"][:71]
    assert_rejected(post(client, request_body), "at least 72")


def test_rejects_too_long(client, request_body):
    request_body["glucose_mgdl"] = request_body["glucose_mgdl"] * 3   # 864 values
    assert_rejected(post(client, request_body), "most recent 48 hours")


def test_rejects_out_of_range_value(client, request_body):
    request_body["glucose_mgdl"][50] = 450
    assert_rejected(post(client, request_body), "outside 40 to 400")


def test_rejects_wearables_and_scenarios(client, request_body):
    assert_rejected(post(client, {**request_body, "wearables": {"heart_rate_mean": [70] * 288}}), "no wearables")
    assert_rejected(post(client, {**request_body, "scenario": "meal_proxy"}), "no scenarios")


def test_rejects_profile_out_of_bounds(client, request_body):
    request_body["profile"]["participants_age"] = 17
    assert_rejected(post(client, request_body), "participants_age", "accepted range")


def test_rejects_body_over_1mb(client):
    r = client.post("/v1/forecast", content=b"{" + b" " * 1_100_000 + b"}",
                    headers={"content-type": "application/json"})
    assert r.status_code == 413
