"""Connection management for a GPU inference stack (Ray dashboard + vLLM).

One :class:`InferenceConnection` fronts BOTH HTTP services of a target:

  * **Ray** dashboard API (Serve + Jobs) at ``ray_url`` — ``get_ray`` /
    ``post_ray`` / ``delete_ray`` return parsed JSON.
  * **vLLM** at ``vllm_url`` — ``get_vllm`` for the OpenAI-style JSON endpoints
    (``/v1/models``) and ``vllm_metrics`` which fetches the Prometheus
    ``/metrics`` text and parses it into ``{metric_name: [{labels, value}]}`` so
    ops code can read TTFT / queue depth / KV-cache stats without a Prometheus
    server.

Bearer auth is optional (many on-prem inference stacks run open); the token is
sent only when configured. All non-2xx responses become ``InferenceApiError``
with a teaching message.

The httpx client is injectable for tests: pass ``client=`` (an object with
``request`` / ``close``). Mock responses expose ``status_code``, ``content``,
``text``, and ``json()``.
"""

from __future__ import annotations

from typing import Any

import httpx

from inference_aiops.config import AppConfig, TargetConfig, load_config

_TIMEOUT = 30.0


# Display labels for each engine, used in teaching error messages.
_ENGINE_LABELS = {"vllm": "vLLM", "sglang": "SGLang", "tgi": "TGI"}


class InferenceApiError(Exception):
    """A Ray/engine call failed; carries a teaching message + status code."""

    def __init__(self, message: str, *, status_code: int | None = None, path: str = "") -> None:
        self.status_code = status_code
        self.path = path
        super().__init__(message)


class EngineCapabilityError(InferenceApiError):
    """A requested operation is not supported by the target's serving engine.

    Raised, e.g., when a Ray-shaped scale/drain write is attempted against a
    single-process engine (SGLang / TGI) that has no such control plane. It
    subclasses :class:`InferenceApiError` so the CLI/MCP error layers already
    surface it as a clean teaching message rather than a traceback.
    """


def _teaching_message(status: int, path: str, body: str, backend: str) -> str:
    """Map a non-2xx status to an actionable, teaching error message."""
    snippet = body[:200].strip()
    if status in (401, 403):
        return (
            f"Authentication failed ({status}) on {backend} {path}. If the "
            f"{backend} API requires a token, set it with 'inference-aiops secret "
            f"set <target>'. {snippet}"
        )
    if status == 404:
        return (
            f"Not found (404) on {backend} {path}. The deployment/replica/model id "
            f"may be stale — list them first. {snippet}"
        )
    if status in (500, 502, 503, 504):
        return (
            f"{backend} server error ({status}) on {path}. The dashboard/engine may "
            f"be starting or overloaded; retry shortly. {snippet}"
        )
    return f"{backend} API error ({status}) on {path}. {snippet}"


def parse_prometheus(text: str) -> dict[str, list[dict]]:
    """Parse Prometheus exposition text into ``{metric: [{labels, value}]}``.

    Ignores ``#`` comment/HELP/TYPE lines. Labels are parsed from the
    ``{k="v",...}`` block. Values that don't parse as float are skipped (a
    malformed line must not crash metric reads).
    """
    out: dict[str, list[dict]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if "{" in line:
                name, rest = line.split("{", 1)
                label_str, _, value_str = rest.rpartition("}")
                labels = _parse_labels(label_str)
            else:
                name, value_str = line.split(None, 1)
                labels = {}
            value = float(value_str.strip().split()[0])
        except (ValueError, IndexError):
            continue
        out.setdefault(name.strip(), []).append({"labels": labels, "value": value})
    return out


def _parse_labels(label_str: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for pair in label_str.split(","):
        if "=" not in pair:
            continue
        k, _, v = pair.partition("=")
        labels[k.strip()] = v.strip().strip('"')
    return labels


class InferenceConnection:
    """A session fronting one target's Ray dashboard + vLLM services."""

    def __init__(self, target: TargetConfig, client: Any | None = None) -> None:
        self._target = target
        headers = {"Accept": "application/json"}
        if target.token:
            headers["Authorization"] = f"Bearer {target.token}"
        self._client = client or httpx.Client(
            verify=target.verify_ssl, timeout=_TIMEOUT, headers=headers
        )

    @property
    def target(self) -> TargetConfig:
        return self._target

    def _request(self, method: str, url: str, path: str, backend: str, **kwargs: Any) -> Any:
        try:
            resp = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise InferenceApiError(
                f"Could not reach {backend} at {url} ({method} {path}): {exc}. "
                f"Check the host/port and that the {backend} service is running.",
                path=path,
            ) from exc
        if not (200 <= resp.status_code < 300):
            raise InferenceApiError(
                _teaching_message(resp.status_code, path, resp.text, backend),
                status_code=resp.status_code, path=path,
            )
        return resp

    @staticmethod
    def _json(resp: Any, method: str, path: str) -> Any:
        # Engine health is a status probe. Some engines return 200 with no body.
        if method == "GET" and path == "/health" and resp.status_code == 200:
            if not resp.content or resp.content.strip().lower() in (b"ok", b"healthy"):
                return {}
        read = method.upper() == "GET"
        if not resp.content and not read:
            return {}
        try:
            data = resp.json() if resp.content else None
        except (ValueError, RecursionError):
            if not read:
                raise httpx.RemoteProtocolError(
                    "Invalid write response. Verify the operation before retrying."
                ) from None
            raise InferenceApiError(
                "Invalid JSON response. Check the API endpoint and any proxy or login page.",
                status_code=resp.status_code, path=path,
            ) from None
        if data is None and read:
            raise InferenceApiError(
                "Expected JSON data, received an empty or null response.",
                status_code=resp.status_code, path=path,
            )
        if path == "/health" and method == "GET" and (
            resp.status_code != 200 or not isinstance(data, dict)
            or data.get("error") or data.get("healthy") is False
            or str(data.get("status", "ok")).lower() not in ("ok", "healthy", "ready", "up")
        ):
            raise InferenceApiError(
                "Unexpected engine health response.", status_code=resp.status_code, path=path,
            )
        if method == "GET" and path == "/v1/models":
            rows = data.get("data") if isinstance(data, dict) else data
            if not isinstance(rows, list) or not all(
                isinstance(r, dict) and r.get("id") for r in rows
            ):
                raise InferenceApiError("Expected an array of model records.", path=path)
        return data

    # ── Ray dashboard (Serve + Jobs) ─────────────────────────────────────
    def get_ray(self, path: str, **kwargs: Any) -> Any:
        url = f"{self._target.ray_url}{path}"
        resp = self._request("GET", url, path, "Ray", **kwargs)
        return self._json(resp, "GET", path)

    def post_ray(self, path: str, *, json: Any = None, **kwargs: Any) -> Any:
        url = f"{self._target.ray_url}{path}"
        resp = self._request("POST", url, path, "Ray", json=json, **kwargs)
        return self._json(resp, "POST", path)

    def put_ray(self, path: str, *, json: Any = None, **kwargs: Any) -> Any:
        url = f"{self._target.ray_url}{path}"
        resp = self._request("PUT", url, path, "Ray", json=json, **kwargs)
        return self._json(resp, "PUT", path)

    def delete_ray(self, path: str, **kwargs: Any) -> Any:
        url = f"{self._target.ray_url}{path}"
        resp = self._request("DELETE", url, path, "Ray", **kwargs)
        return self._json(resp, "DELETE", path)

    # ── vLLM (OpenAI JSON + Prometheus metrics) ──────────────────────────
    def get_vllm(self, path: str, **kwargs: Any) -> Any:
        url = f"{self._target.vllm_url}{path}"
        resp = self._request("GET", url, path, "vLLM", **kwargs)
        return self._json(resp, "GET", path)

    def post_vllm(self, path: str, *, json: Any = None, **kwargs: Any) -> Any:
        url = f"{self._target.vllm_url}{path}"
        resp = self._request("POST", url, path, "vLLM", json=json, **kwargs)
        return self._json(resp, "POST", path)

    def vllm_metrics(self) -> dict[str, list[dict]]:
        """Fetch and parse the vLLM Prometheus ``/metrics`` endpoint."""
        resp = self._request("GET", f"{self._target.vllm_url}/metrics", "/metrics", "vLLM")
        return parse_prometheus(resp.text or "")

    # ── engine-agnostic surface (vLLM / SGLang / TGI) ────────────────────
    @property
    def _engine_label(self) -> str:
        return _ENGINE_LABELS.get(self._target.engine, self._target.engine or "engine")

    def get_engine(self, path: str, **kwargs: Any) -> Any:
        """GET a JSON path on the target's serving engine (any engine)."""
        url = f"{self._target.engine_url}{path}"
        resp = self._request("GET", url, path, self._engine_label, **kwargs)
        return self._json(resp, "GET", path)

    def engine_metrics(self) -> dict[str, list[dict]]:
        """Fetch and parse the engine's Prometheus ``/metrics`` endpoint."""
        resp = self._request(
            "GET", f"{self._target.engine_url}/metrics", "/metrics", self._engine_label
        )
        return parse_prometheus(resp.text or "")

    def close(self) -> None:
        self._client.close()


class ConnectionManager:
    """Manages connections to multiple inference targets with session reuse."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._connections: dict[str, InferenceConnection] = {}

    @classmethod
    def from_config(cls, config: AppConfig | None = None) -> ConnectionManager:
        cfg = config or load_config()
        return cls(cfg)

    def connect(self, target_name: str | None = None) -> InferenceConnection:
        target = (
            self._config.get_target(target_name)
            if target_name
            else self._config.default_target
        )
        cached = self._connections.get(target.name)
        if cached is not None:
            return cached
        conn = InferenceConnection(target)
        self._connections[target.name] = conn
        return conn

    def disconnect(self, target_name: str) -> None:
        conn = self._connections.pop(target_name, None)
        if conn is not None:
            conn.close()

    def disconnect_all(self) -> None:
        for name in list(self._connections):
            self.disconnect(name)

    def list_targets(self) -> list[str]:
        return [t.name for t in self._config.targets]

    def list_connected(self) -> list[str]:
        return list(self._connections.keys())
