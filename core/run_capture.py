"""Porosh run capture: per-node timing, phases, memory and model-load log lines for every ComfyUI run.

Works for any workflow, including runs started from the browser, because it wraps
PromptServer.send_sync (every execution event passes through it) instead of needing
the submitting client's websocket.

Routes:
  GET /porosh/capture/list            recent runs (newest first), summary only
  GET /porosh/capture/latest          newest finished run, full record
  GET /porosh/capture/{prompt_id}     one run, full record
"""
from __future__ import annotations

import collections
import datetime as _dt
import threading
import time

_MAX_RUNS = 50
_SAMPLE_SECONDS = 0.25
_LOG_KEYS = ("load", "unload", "Prompt executed", "Requested", "offload", "memory", "Model ")

_PHASES = (
    ("load", ("Loader", "LoadDiffusion", "LoadCLIP", "LoadVAE", "UnetLoader", "CheckpointLoader")),
    ("text_encode", ("TextEncode", "CLIPText", "PromptEach", "TextJoin")),
    ("image_encode", ("VAEEncode", "ReferenceLatent", "LoadImage", "LongestSide")),
    ("sample", ("KSampler", "SamplerCustom", "Sampler")),
    ("decode", ("VAEDecode",)),
    ("save", ("Save", "Preview", "ImageGrid")),
)

_lock = threading.Lock()
_runs: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
_state = {"current": None, "node": None, "node_t": None}


def _now() -> float:
    return time.perf_counter()


def _wall() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def phase_of(class_type: str) -> str:
    for phase, keys in _PHASES:
        if any(k in class_type for k in keys):
            return phase
    return "other"


def _memory() -> dict:
    out = {}
    try:
        import comfy.model_management as mm
        import torch

        dev = mm.get_torch_device()
        out["device"] = str(dev)
        free_total = None
        if dev.type == "cuda":
            free_total = torch.cuda.mem_get_info(dev)
            out["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
        elif dev.type == "xpu" and hasattr(torch, "xpu"):
            try:
                free_total = torch.xpu.mem_get_info(dev)
            except Exception:
                free_total = None
            try:
                out["peak_allocated_mb"] = round(torch.xpu.max_memory_allocated(dev) / 2**20, 1)
            except Exception:
                pass
        if free_total:
            free, total = free_total
            out["used_mb"] = round((total - free) / 2**20, 1)
            out["total_mb"] = round(total / 2**20, 1)
    except Exception as exc:  # memory reporting must never break a run
        out["error"] = str(exc)[:120]
    try:
        import psutil

        out["rss_mb"] = round(psutil.Process().memory_info().rss / 2**20, 1)
        out["ram_available_mb"] = round(psutil.virtual_memory().available / 2**20, 1)
    except Exception:
        pass
    return out


def _class_of(prompt_id: str, node_id: str) -> str:
    try:
        from server import PromptServer

        queue = PromptServer.instance.prompt_queue
        for item in getattr(queue, "currently_running", {}).values():
            if item[1] == prompt_id:
                node = item[2].get(str(node_id)) or {}
                return node.get("class_type", "?")
    except Exception:
        pass
    return "?"


def _sampler(run: dict) -> None:
    peak_used = 0.0
    peak_rss = 0.0
    while run.get("end_t") is None:
        m = _memory()
        peak_used = max(peak_used, m.get("used_mb", 0.0))
        peak_rss = max(peak_rss, m.get("rss_mb", 0.0))
        run["memory"]["peak_device_used_mb"] = peak_used
        run["memory"]["peak_rss_mb"] = peak_rss
        run["memory"]["samples"].append([round(_now() - run["start_t"], 3), m.get("used_mb"), m.get("rss_mb")])
        if len(run["memory"]["samples"]) > 4000:
            del run["memory"]["samples"][::2]
        time.sleep(_SAMPLE_SECONDS)


def _close_node(run: dict, t: float) -> None:
    if _state["node"] is None:
        return
    node = run["nodes"].get(_state["node"])
    if node is not None and node.get("seconds") is None:
        node["seconds"] = round(t - _state["node_t"], 4)
    _state["node"] = None


def _start(prompt_id: str) -> None:
    t = _now()
    try:
        import torch
        import comfy.model_management as mm

        dev = mm.get_torch_device()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        elif dev.type == "xpu" and hasattr(torch.xpu, "reset_peak_memory_stats"):
            torch.xpu.reset_peak_memory_stats(dev)
    except Exception:
        pass
    run = {
        "prompt_id": prompt_id,
        "start_wall": _wall(),
        "start_t": t,
        "end_t": None,
        "status": "running",
        "nodes": collections.OrderedDict(),
        "cached": [],
        "progress": {},
        "memory": {"start": _memory(), "samples": [], "peak_device_used_mb": 0.0, "peak_rss_mb": 0.0},
    }
    with _lock:
        _runs[prompt_id] = run
        while len(_runs) > _MAX_RUNS:
            _runs.popitem(last=False)
    _state.update(current=prompt_id, node=None, node_t=None)
    threading.Thread(target=_sampler, args=(run,), daemon=True, name="porosh-capture").start()


def _finish(run: dict, status: str) -> None:
    t = _now()
    _close_node(run, t)
    run["end_t"] = t
    run["status"] = status
    run["end_wall"] = _wall()
    run["total_seconds"] = round(t - run["start_t"], 4)
    run["memory"]["end"] = _memory()
    phases = collections.OrderedDict()
    for node in run["nodes"].values():
        p = node["phase"]
        phases[p] = round(phases.get(p, 0.0) + (node.get("seconds") or 0.0), 4)
    run["phases"] = phases
    run["log"] = _logs_between(run["start_wall"], run["end_wall"])
    _state.update(current=None, node=None, node_t=None)


def _logs_between(start_iso: str, end_iso: str) -> list:
    try:
        import app.logger as logger

        lines = []
        for entry in list(logger.get_logs() or []):
            t = entry.get("t", "")
            msg = entry.get("m", "").strip()
            if msg and start_iso[:19] <= t[:19].replace(" ", "T") <= end_iso[:19] and any(k in msg for k in _LOG_KEYS):
                lines.append([t, msg[:300]])
        return lines[-200:]
    except Exception:
        return []


def on_event(event: str, data) -> None:
    if not isinstance(data, dict):
        return
    prompt_id = data.get("prompt_id")
    t = _now()
    if event == "execution_start" and prompt_id:
        _start(prompt_id)
        return
    run = _runs.get(prompt_id or _state["current"] or "")
    if run is None or run.get("end_t") is not None:
        return
    if event == "execution_cached":
        run["cached"] = [str(n) for n in data.get("nodes", [])]
    elif event == "executing":
        _close_node(run, t)
        node_id = data.get("node")
        if node_id is None:
            _finish(run, "success")
            return
        node_id = str(node_id)
        cls = _class_of(run["prompt_id"], node_id)
        run["nodes"][node_id] = {
            "class_type": cls,
            "phase": phase_of(cls),
            "start": round(t - run["start_t"], 4),
            "seconds": None,
        }
        _state.update(node=node_id, node_t=t)
    elif event == "progress":
        node_id = str(data.get("node"))
        run["progress"][node_id] = [data.get("value"), data.get("max")]
    elif event in ("execution_success",):
        _finish(run, "success")
    elif event in ("execution_error", "execution_interrupted"):
        _finish(run, event.replace("execution_", ""))


def _public(run: dict, full: bool) -> dict:
    keys = ("prompt_id", "status", "start_wall", "end_wall", "total_seconds", "phases")
    out = {k: run.get(k) for k in keys}
    out["peak_device_used_mb"] = run["memory"].get("peak_device_used_mb")
    out["peak_rss_mb"] = run["memory"].get("peak_rss_mb")
    if full:
        out.update(nodes=run["nodes"], cached=run["cached"], progress=run["progress"], memory=run["memory"], log=run.get("log", []))
    return out


def install(server_instance) -> None:
    if getattr(server_instance, "_porosh_capture_installed", False):
        return
    original = server_instance.send_sync

    def send_sync(event, data, sid=None):
        try:
            on_event(event, data)
        except Exception:
            pass
        return original(event, data, sid)

    server_instance.send_sync = send_sync
    server_instance._porosh_capture_installed = True

    from aiohttp import web

    routes = server_instance.routes

    @routes.get("/porosh/capture/list")
    async def _list(request):
        with _lock:
            runs = list(_runs.values())[::-1]
        return web.json_response([_public(r, False) for r in runs])

    @routes.get("/porosh/capture/latest")
    async def _latest(request):
        with _lock:
            done = [r for r in _runs.values() if r.get("end_t") is not None]
        if not done:
            return web.json_response({"error": "no finished run yet"}, status=404)
        return web.json_response(_public(done[-1], True))

    @routes.get("/porosh/capture/{prompt_id}")
    async def _one(request):
        run = _runs.get(request.match_info["prompt_id"])
        if run is None:
            return web.json_response({"error": "unknown prompt_id"}, status=404)
        return web.json_response(_public(run, True))
