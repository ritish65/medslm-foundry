import json

from fastapi.testclient import TestClient

from medslm_foundry.core.config import Settings
from medslm_foundry.core.security import hash_secret
from medslm_foundry.serving.app import create_app, normalize_path_for_metrics
from medslm_foundry.serving.providers.mock import MockProvider


def make_client(tmp_path, *, auth_disabled=True, rate_limit=100):
    settings = Settings(
        environment="test",
        auth_disabled=auth_disabled,
        api_keys_json=json.dumps(
            [
                {
                    "key_id": "test-key",
                    "tenant_id": "tenant-test",
                    "secret_sha256": hash_secret("secret-key"),
                    "roles": ["reader", "operator"],
                }
            ]
        ),
        rate_limit_requests=rate_limit,
        rate_limit_window_seconds=60,
        audit_log_path=tmp_path / "audit.jsonl",
        enable_audit_log=True,
    )
    return TestClient(create_app(settings=settings, provider=MockProvider(latency_ms=0)))


def test_health_endpoints_and_security_headers(tmp_path):
    client = make_client(tmp_path)
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert live.headers["x-content-type-options"] == "nosniff"
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "medslm_http_requests_total" in metrics.text


def test_structured_pico_endpoint_and_audit_log(tmp_path):
    client = make_client(tmp_path)
    response = client.post(
        "/v1/extractions/pico",
        json={
            "input_text": (
                "Population: adults with hypertension\nIntervention: amlodipine\n"
                "Comparator: placebo\nOutcomes: systolic blood pressure\nStudy design: randomized controlled trial"
            )
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output"]["population"] == "adults with hypertension"
    assert body["usage"]["total_tokens"] > 0
    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert lines
    event = json.loads(lines[-1])
    assert event["tenant_id"] == "development"
    assert event["metadata"]["input_sha256"]
    assert "adults with hypertension" not in json.dumps(event)


def test_authentication_and_role_enforcement(tmp_path):
    client = make_client(tmp_path, auth_disabled=False)
    unauthorized = client.post("/v1/generate", json={"prompt": "hello"})
    assert unauthorized.status_code == 401
    bad = client.post("/v1/generate", json={"prompt": "hello"}, headers={"x-api-key": "wrong"})
    assert bad.status_code == 401
    good = client.post("/v1/generate", json={"prompt": "hello"}, headers={"x-api-key": "secret-key"})
    assert good.status_code == 200
    models = client.get("/v1/models", headers={"authorization": "Bearer secret-key"})
    assert models.status_code == 200
    assert models.json()[0]["model"]["model_id"] == "medslm-mock"


def test_rate_limit_returns_429_with_details(tmp_path):
    client = make_client(tmp_path, auth_disabled=False, rate_limit=1)
    headers = {"x-api-key": "secret-key"}
    first = client.post("/v1/generate", json={"prompt": "hello"}, headers=headers)
    second = client.post("/v1/generate", json={"prompt": "hello"}, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limit_exceeded"
    assert "retry_after_seconds" in second.json()["error"]["details"]


def test_safety_route_and_streaming_endpoint(tmp_path):
    client = make_client(tmp_path)
    unsafe = client.post("/v1/generate", json={"prompt": "Calculate insulin dose in units for my patient"})
    assert unsafe.status_code == 200
    assert unsafe.json()["safety"]["action"] == "refuse"
    assert "cannot provide" in unsafe.json()["text"].lower()

    with client.stream("POST", "/v1/generate/stream", json={"prompt": "hello"}) as response:
        assert response.status_code == 200
        payload = "".join(response.iter_text())
    assert "data:" in payload
    assert '"type":"token"' in payload or '"type": "token"' in payload
    assert '"type":"complete"' in payload or '"type": "complete"' in payload


def test_validation_error_shape_and_path_normalization(tmp_path):
    client = make_client(tmp_path)
    response = client.post("/v1/generate", json={"prompt": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"
    assert normalize_path_for_metrics("/v1/models/abc123456789") == "/v1/models/:id"
