"""Small loopback client for Rupokar's existing job contract; no Comfy dependency."""
import http.client
import json
import math
import re
from urllib.parse import urlsplit

CONTRACT = "rupokar.job/1"
JOBS = "/rupokar/v1/jobs"
TERMINAL = {"completed", "failed", "cancelled"}
TASKS = {"txt2img": "img_gen", "img2img": "img_gen", "inpaint": "img_gen",
         "edit": "img_gen", "t2v": "vid_gen", "i2v": "vid_gen",
         "flf2v": "vid_gen", "ref2v": "vid_gen", "upscale": "upscale",
         "music": "audio_gen"}
MAX_BYTES = 64 * 1024 * 1024


def job(task, recipe, params):
    if task not in TASKS or not isinstance(recipe, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", recipe):
        raise ValueError("Use a supported task and explicit recipe ID")
    if not isinstance(params, dict):
        raise ValueError("Job params must be an object")
    return {"contract": CONTRACT, "mode": TASKS[task], "task": task,
            "model": {"recipe": recipe}, "params": params}


class RupokarError(RuntimeError):
    pass


class RupokarClient:
    def __init__(self, endpoint="http://127.0.0.1:1234", timeout=10):
        u = urlsplit(endpoint)
        if (u.scheme != "http" or u.hostname not in ("127.0.0.1", "::1")
                or u.username or u.password or u.path not in ("", "/")
                or u.query or u.fragment or not u.port):
            raise ValueError("Use an explicit loopback HTTP address and port")
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError("Invalid connection timeout")
        self.host, self.port, self.timeout = u.hostname, u.port, timeout

    def _request(self, method, path, expected, payload=None):
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        if body is not None and len(body) > MAX_BYTES:
            raise ValueError("Job exceeds transfer budget")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request(method, path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status not in expected:
                    detail = response.read(4096).decode("utf-8", errors="replace")
                    raise RupokarError(f"Rupokar HTTP {response.status}: {detail}")
                data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise RupokarError("Rupokar reply exceeds transfer budget")
                value = json.loads(data)
                if not isinstance(value, dict):
                    raise RupokarError("Expected a job object")
                return value
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RupokarError(f"Rupokar transport failed: {exc}") from exc
        finally:
            conn.close()

    @staticmethod
    def _path(job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
            raise ValueError("Invalid job ID")
        return JOBS + "/" + job_id

    def status(self):
        result = self._request("GET", "/rupokar/v1/status", (200,))
        if not re.fullmatch(r"rupokar\.job/1(?:\.\d+)?", str(result.get("contract", ""))):
            raise RupokarError("Unsupported Rupokar contract")
        return result

    def submit(self, request):
        # Never automatically retry a submission: it may already be queued.
        result = self._request("POST", JOBS, (202,), request)
        self._path(result.get("id"))
        if result.get("status") != "queued":
            raise RupokarError("Unexpected submission status")
        return result["id"]

    def poll(self, job_id):
        result = self._request("GET", self._path(job_id), (200,))
        if result.get("id") != job_id or result.get("status") not in TERMINAL | {"queued", "generating"}:
            raise RupokarError("Invalid job status reply")
        return result

    def cancel(self, job_id):
        return self._request("POST", self._path(job_id) + "/cancel", (200,), {})
