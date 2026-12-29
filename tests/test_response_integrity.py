"""Exercise the public read path with real HTTPX response decoding."""

import httpx
import pytest

from inference_aiops.config import TargetConfig
from inference_aiops.connection import InferenceApiError, InferenceConnection

PATH = "/v1/models"


def _connection(monkeypatch, response, method="GET", path=PATH):
    def handler(request):
        assert request.method == method and request.url.path.endswith(path)
        return response

    target = TargetConfig(name="lab", host="api.test")
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test")
    return InferenceConnection(target, client=client)


@pytest.mark.parametrize(
    "status, body",
    [
        (200, b""),
        (204, b""),
        (200, b"   "),
        (200, b"null"),
        (200, b"<html>private-marker</html>"),
        (200, b'{"items":['),
        (200, b"\xff"),
    ],
)
def test_invalid_read_is_not_an_empty_inventory(monkeypatch, status, body):
    conn = _connection(monkeypatch, httpx.Response(status, content=body))
    with pytest.raises(InferenceApiError) as raised:
        conn.get_vllm(PATH)
    assert raised.value.status_code == status
    assert raised.value.path == PATH
    assert "private-marker" not in str(raised.value)


def test_valid_json_still_passes_through(monkeypatch):
    payload = {"data": []}
    conn = _connection(monkeypatch, httpx.Response(200, json=payload))
    assert conn.get_vllm(PATH) == payload


def test_empty_write_ack_and_unreadable_write_response(monkeypatch):
    from inference_aiops.mcp_server._shared import tool_errors

    conn = _connection(monkeypatch, httpx.Response(204), "DELETE", "/api/serve/applications/")
    assert conn.delete_ray("/api/serve/applications/") == {}

    # The write was sent. Losing the response is not confirmation either way.
    conn = _connection(
        monkeypatch,
        httpx.Response(200, text="<html>private-marker</html>"),
        "DELETE",
        "/api/serve/applications/",
    )

    @tool_errors()
    def perform():
        return conn.delete_ray("/api/serve/applications/")

    outcome = perform()
    assert outcome["outcomeUnknown"] is True
    assert "private-marker" not in str(outcome)


@pytest.mark.parametrize(
    "body,expected",
    [(b"", True), (b"OK", True), (b"<html>login</html>", False), (b'{"error":"failed"}', False)],
)
def test_health_status_body(monkeypatch, body, expected):
    from inference_aiops.ops.engine import engine_health

    conn = _connection(monkeypatch, httpx.Response(200, content=body), path="/health")
    assert engine_health(conn)["healthy"] is expected


def test_unreadable_tgi_identity_is_not_an_empty_inventory(monkeypatch):
    from inference_aiops.ops.engine import engine_inventory

    conn = _connection(monkeypatch, httpx.Response(200, text="login"), path="/info")
    conn._target = TargetConfig(name="lab", host="api.test", engine="tgi")
    result = engine_inventory(conn)
    assert result.get("error") and "models" not in result


def test_unknown_metrics_do_not_exclude_backpressure():
    from types import SimpleNamespace

    from inference_aiops.ops.engine import diagnose_engine_latency, get_engine_queue_depth

    conn = SimpleNamespace(engine_metrics=lambda: {})
    result = get_engine_queue_depth(conn)
    assert result["numWaiting"] is result["numRunning"] is result["backpressure"] is None
    assert not diagnose_engine_latency(conn)["probableCauses"]
