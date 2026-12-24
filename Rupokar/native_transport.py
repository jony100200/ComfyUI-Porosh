"""Thin ComfyUI adapter; HTTP transport is native Rust/PyO3."""
import json
from urllib.parse import urlsplit

def http_json(url, payload=None, timeout=30.0):
    try:
        from porosh_native import rupokar_http
    except ImportError as exc:
        raise RuntimeError("Install the updated Porosh native extension with rupokar_http first") from exc
    u = urlsplit(url)
    if u.scheme != "http" or u.hostname != "127.0.0.1" or not u.port or u.username or u.password or u.query or u.fragment:
        raise ValueError("Use an explicit IPv4 loopback endpoint, e.g. http://127.0.0.1:18427")
    method = "GET" if payload is None else "POST"
    body = b"" if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    status, raw = rupokar_http(u.port, method, u.path, body, int(timeout * 1000))
    if status not in (200, 202):
        raise RuntimeError(f"Rupokar HTTP {status}: {raw[:4096].decode('utf-8', 'replace')}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError("Expected a Rupokar JSON object")
    return value
