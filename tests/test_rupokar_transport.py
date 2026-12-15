"""CPU-only contract checks for the Porosh Rupokar adapter."""
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "Rupokar" / "native_transport.py"
spec = importlib.util.spec_from_file_location("test_rupokar_native_transport", path)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)

class TransportTest(unittest.TestCase):
    def test_native_get_and_post(self):
        calls = []
        def native(port, method, path, body, timeout):
            calls.append((port, method, path, body, timeout))
            return 202 if method == "POST" else 200, b'{"id":"test-job"}'
        with patch.dict(sys.modules, {"porosh_native": types.SimpleNamespace(rupokar_http=native)}):
            base = "http://127.0.0.1:1234/rupokar/v1/jobs"
            self.assertEqual(transport.http_json(base)["id"], "test-job")
            transport.http_json(base, {"contract": "rupokar.job/1"})
        self.assertEqual(calls[0], (1234, "GET", "/rupokar/v1/jobs", b"", 30000))
        self.assertEqual(calls[1][1], "POST")
        self.assertEqual(json.loads(calls[1][3]), {"contract": "rupokar.job/1"})
    def test_nonlocal_endpoint_rejected(self):
        def forbidden(*args):
            self.fail("Nonlocal call reached native transport")
        with patch.dict(sys.modules, {"porosh_native": types.SimpleNamespace(rupokar_http=forbidden)}):
            for url in ("http://localhost:1234/rupokar/v1/status", "https://127.0.0.1:1234/rupokar/v1/status", "http://127.0.0.1:1234/rupokar/v1/status?extra=1"):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    transport.http_json(url)
    def test_http_failure(self):
        with patch.dict(sys.modules, {"porosh_native": types.SimpleNamespace(rupokar_http=lambda *args: (503, b"unavailable"))}):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                transport.http_json("http://127.0.0.1:1234/rupokar/v1/status")
    def test_nonobject_payload(self):
        with patch.dict(sys.modules, {"porosh_native": types.SimpleNamespace(rupokar_http=lambda *args: (200, b"[]"))}):
            with self.assertRaisesRegex(RuntimeError, "JSON object"):
                transport.http_json("http://127.0.0.1:1234/rupokar/v1/status")
    def test_missing_extension(self):
        with patch.dict(sys.modules, {"porosh_native": None}):
            with self.assertRaisesRegex(RuntimeError, "Install the updated"):
                transport.http_json("http://127.0.0.1:1234/rupokar/v1/status")

if __name__ == "__main__":
    unittest.main()
