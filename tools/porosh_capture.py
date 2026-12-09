#!/usr/bin/env python3
"""Record how fast a ComfyUI workflow runs: load, encode, sample, decode, save, memory.

Needs ComfyUI with ComfyUI-Porosh loaded (it serves /porosh/capture/*).

  # Submit an API-format workflow and record it (optionally screen-record with Cholpo)
  python porosh_capture.py run --workflow ours_api.json --label "KS Klein4B" --runs 3 --record 90

  # Record runs you start yourself in the browser (works for any workflow, e.g. Pixaroma's)
  python porosh_capture.py watch --label "Pixaroma Klein9B" --count 3 --record 120

  # Side-by-side table from saved runs
  python porosh_capture.py compare --out-dir captures

Each run writes <label>_<n>.json (full record), <label>_<n>.srt (phase captions aligned to the
screen recording, import into Cholpo or any editor) and appends one row to captures.csv.
Screen recording uses `cholpo screen-record`; set CHOLPO_BIN or put cholpo on PATH.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

PHASES = ("load", "text_encode", "image_encode", "sample", "decode", "save", "other")
LABELS = {
    "load": "Loading models",
    "text_encode": "Reading the prompt",
    "image_encode": "Reading the picture",
    "sample": "Generating",
    "decode": "Decoding",
    "save": "Saving",
    "other": "Other",
}


def http(host: str, path: str, body: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(host.rstrip("/") + path, method="POST" if body is not None else "GET")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "run"


def start_recording(seconds: int, out: Path, cholpo: str | None):
    exe = cholpo or os.environ.get("CHOLPO_BIN") or shutil.which("cholpo")
    if not exe:
        print("screen recording skipped: set CHOLPO_BIN or --cholpo", file=sys.stderr)
        return None, None
    cmd = [exe, "screen-record", "--out", str(out), "--seconds", str(seconds), "--mic", "none"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    started = time.time()
    time.sleep(1.5)  # ffmpeg warm-up before the run starts
    return proc, started


def wait_run(host: str, prompt_id: str, timeout: float) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        try:
            rec = http(host, f"/porosh/capture/{prompt_id}")
            if rec.get("status") not in (None, "running"):
                return rec
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"run {prompt_id} did not finish in {timeout}s")


def srt_time(s: float) -> str:
    s = max(0.0, s)
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_srt(rec: dict, offset: float, path: Path, label: str) -> None:
    """Merge consecutive nodes of the same phase into one caption with its elapsed time."""
    blocks = []
    for node in rec.get("nodes", {}).values():
        sec = node.get("seconds") or 0.0
        if sec < 0.05:
            continue
        if blocks and blocks[-1][0] == node["phase"]:
            blocks[-1][2] = node["start"] + sec
        else:
            blocks.append([node["phase"], node["start"], node["start"] + sec])
    lines = []
    for i, (phase, a, b) in enumerate(blocks, 1):
        lines += [str(i), f"{srt_time(a + offset)} --> {srt_time(b + offset)}", f"{label}: {LABELS[phase]} {b - a:.1f} s", ""]
    total = rec.get("total_seconds") or 0.0
    lines += [str(len(blocks) + 1), f"{srt_time(total + offset)} --> {srt_time(total + offset + 3)}", f"{label}: done in {total:.1f} s", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def save(rec: dict, label: str, n: int, out_dir: Path, rec_start: float | None, video: Path | None, note: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{safe(label)}_{n:02d}"
    rec = dict(rec, label=label, run_index=n, note=note, video=str(video) if video else None)
    offset = 0.0
    if rec_start is not None:
        start = datetime.fromisoformat(rec["start_wall"]).timestamp()
        offset = round(start - rec_start, 3)
        rec["video_offset_seconds"] = offset
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    write_srt(rec, offset, out_dir / f"{stem}.srt", label)
    row = {
        "label": label,
        "run": n,
        "prompt_id": rec["prompt_id"],
        "status": rec["status"],
        "start": rec["start_wall"],
        "total_s": rec.get("total_seconds"),
        **{f"{p}_s": (rec.get("phases") or {}).get(p, 0.0) for p in PHASES},
        "cached_nodes": len(rec.get("cached", [])),
        "peak_device_used_mb": rec.get("peak_device_used_mb"),
        "peak_rss_mb": rec.get("peak_rss_mb"),
        "device": (rec.get("memory", {}).get("start") or {}).get("device"),
        "note": note,
    }
    csv_path = out_dir / "captures.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    phases = ", ".join(f"{p} {v:.1f}s" for p, v in (rec.get("phases") or {}).items())
    print(f"[{label} #{n}] {rec['status']} total {rec.get('total_seconds')}s | {phases} | "
          f"peak device {rec.get('peak_device_used_mb')} MB, RAM {rec.get('peak_rss_mb')} MB -> {out_dir / stem}.json")


def server_capture_available(host: str) -> bool:
    try:
        http(host, "/porosh/capture/list", timeout=5)
        return True
    except Exception:
        return False


def phase_of(cls: str) -> str:
    table = (
        ("load", ("Loader", "LoadDiffusion", "LoadCLIP", "LoadVAE", "CheckpointLoader")),
        ("text_encode", ("TextEncode", "CLIPText", "PromptEach", "TextJoin")),
        ("image_encode", ("VAEEncode", "ReferenceLatent", "LoadImage", "ImageScale", "LongestSide")),
        ("sample", ("KSampler", "SamplerCustom", "Sampler")),
        ("decode", ("VAEDecode",)),
        ("save", ("Save", "Preview", "ImageGrid")),
    )
    for phase, keys in table:
        if any(k in cls for k in keys):
            return phase
    return "other"


def client_capture(host: str, graph: dict, timeout: float) -> dict:
    """Capture without the Porosh server module: we submit, so the websocket events come to us.
    Device memory is the whole card (other processes included); see used_start_mb for the baseline."""
    import threading

    import websocket  # websocket-client

    client = uuid.uuid4().hex
    ws = websocket.create_connection(host.replace("http", "ws", 1).rstrip("/") + f"/ws?clientId={client}", timeout=timeout)

    def used_mb():
        d = http(host, "/system_stats", timeout=5)["devices"][0]
        return round((d["vram_total"] - d["vram_free"]) / 2**20, 1), d["name"], round(
            (lambda s: (s["ram_total"] - s["ram_free"]) / 2**20)(http(host, "/system_stats", timeout=5)["system"]), 1)

    base_used, device, base_ram = used_mb()
    mem = {"samples": [], "peak_device_used_mb": base_used, "peak_ram_used_mb": base_ram}
    done = threading.Event()
    t0_holder = {}

    def sampler():
        while not done.is_set():
            try:
                u, _, r = used_mb()
                mem["peak_device_used_mb"] = max(mem["peak_device_used_mb"], u)
                mem["peak_ram_used_mb"] = max(mem["peak_ram_used_mb"], r)
                if "t0" in t0_holder:
                    mem["samples"].append([round(time.perf_counter() - t0_holder["t0"], 2), u, r])
            except Exception:
                pass
            time.sleep(0.5)

    threading.Thread(target=sampler, daemon=True).start()
    pid = http(host, "/prompt", {"prompt": graph, "client_id": client})["prompt_id"]
    nodes, cached, progress = {}, [], {}
    current, status, start_wall = None, "running", None
    t0 = None
    end = time.time() + timeout
    while time.time() < end:
        raw = ws.recv()
        if not isinstance(raw, str):
            continue
        msg = json.loads(raw)
        data = msg.get("data") or {}
        if data.get("prompt_id") not in (None, pid):
            continue
        now = time.perf_counter()
        ev = msg.get("type")
        if ev == "execution_start":
            t0 = t0_holder["t0"] = now
            start_wall = datetime.now().astimezone().isoformat(timespec="milliseconds")
        elif ev == "execution_cached":
            cached = [str(n) for n in data.get("nodes", [])]
        elif ev == "progress":
            progress[str(data.get("node"))] = [data.get("value"), data.get("max")]
        elif ev == "executing" and t0 is not None:
            if current is not None:
                nodes[current]["seconds"] = round(now - t0 - nodes[current]["start"], 4)
            node = data.get("node")
            if node is None:
                status = "success"
                break
            cls = graph.get(str(node), {}).get("class_type", "?")
            current = str(node)
            nodes[current] = {"class_type": cls, "phase": phase_of(cls), "start": round(now - t0, 4), "seconds": None}
        elif ev in ("execution_error", "execution_interrupted"):
            status = ev.replace("execution_", "")
            mem["error"] = json.dumps(data)[:600]
            break
    total = round(time.perf_counter() - t0, 4) if t0 else None
    done.set()
    ws.close()
    phases = {}
    for n in nodes.values():
        phases[n["phase"]] = round(phases.get(n["phase"], 0.0) + (n["seconds"] or 0.0), 4)
    try:
        logs = [[e["t"], e["m"].strip()[:300]] for e in http(host, "/internal/logs/raw")["entries"]
                if start_wall and e["t"][:19] >= start_wall[:19] and any(k in e["m"] for k in ("load", "Requested", "Prompt executed", "offload"))]
    except Exception:
        logs = []
    return {
        "prompt_id": pid, "status": status, "start_wall": start_wall,
        "end_wall": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "total_seconds": total, "phases": phases, "nodes": nodes, "cached": cached, "progress": progress,
        "peak_device_used_mb": mem["peak_device_used_mb"], "peak_rss_mb": mem["peak_ram_used_mb"],
        "memory": {"start": {"device": device, "used_start_mb": base_used, "ram_used_start_mb": base_ram,
                             "scope": "whole card and whole machine RAM (client mode)"}, **mem},
        "log": logs[-200:], "capture_mode": "client",
    }


def cmd_run(a) -> None:
    graph = json.loads(Path(a.workflow).read_text(encoding="utf-8"))
    graph = graph.get("prompt", graph)
    if "nodes" in graph:
        sys.exit("This is a UI workflow. Export it with 'Export (API)' in ComfyUI, or use `watch` and press Run in the browser.")
    base = json.loads(json.dumps(graph))
    if a.free_first:
        http(a.host, "/free", {"unload_models": True, "free_memory": True})
        time.sleep(3)
    for n in range(1, a.runs + 1):
        if a.vary_seed:
            graph = json.loads(json.dumps(base))
            for node in graph.values():
                for key in ("seed", "noise_seed"):
                    if isinstance(node.get("inputs", {}).get(key), int):
                        node["inputs"][key] += n - 1
                state = node.get("inputs", {}).get("SeedState")  # Pixaroma Seed node keeps its seed in hidden state
                if isinstance(state, str) and '"seed"' in state:
                    s = json.loads(state)
                    s["seed"] = int(s.get("seed", 0)) + n - 1
                    node["inputs"]["SeedState"] = json.dumps(s)
        video = Path(a.out_dir) / f"{safe(a.label)}_{n:02d}.mp4" if a.record else None
        proc, rec_start = start_recording(a.record, video, a.cholpo) if video else (None, None)
        if server_capture_available(a.host):
            client = uuid.uuid4().hex
            pid = http(a.host, "/prompt", {"prompt": graph, "client_id": client})["prompt_id"]
            rec = wait_run(a.host, pid, a.timeout)
        else:
            rec = client_capture(a.host, graph, a.timeout)
        save(rec, a.label, n, Path(a.out_dir), rec_start, video, a.note)
        if proc:
            proc.wait()


def cmd_watch(a) -> None:
    seen = {r["prompt_id"] for r in http(a.host, "/porosh/capture/list")}
    for n in range(1, a.count + 1):
        video = Path(a.out_dir) / f"{safe(a.label)}_{n:02d}.mp4" if a.record else None
        proc, rec_start = start_recording(a.record, video, a.cholpo) if video else (None, None)
        print(f"[{a.label} #{n}] waiting: press Run in ComfyUI now")
        end = time.time() + a.timeout
        rec = None
        while time.time() < end and rec is None:
            for r in http(a.host, "/porosh/capture/list"):
                if r["prompt_id"] not in seen and r["status"] != "running":
                    rec = http(a.host, f"/porosh/capture/{r['prompt_id']}")
                    seen.add(r["prompt_id"])
                    break
            time.sleep(0.5)
        if rec is None:
            sys.exit("no run finished before the timeout")
        save(rec, a.label, n, Path(a.out_dir), rec_start, video, a.note)
        if proc:
            proc.wait()


def cmd_compare(a) -> None:
    rows = list(csv.DictReader((Path(a.out_dir) / "captures.csv").open(encoding="utf-8")))
    by = {}
    for r in rows:
        if r["status"] == "success":
            by.setdefault(r["label"], []).append(r)
    print("| Workflow | first run s | later runs mean s | generating s | peak device MB | peak RAM MB | runs |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, rs in by.items():
        rs.sort(key=lambda r: int(r["run"]))
        later = [float(r["total_s"]) for r in rs[1:]] or [float(rs[0]["total_s"])]
        gen = sum(float(r["sample_s"]) for r in rs) / len(rs)
        dev = max(float(r["peak_device_used_mb"] or 0) for r in rs)
        ram = max(float(r["peak_rss_mb"] or 0) for r in rs)
        print(f"| {label} | {float(rs[0]['total_s']):.1f} | {sum(later) / len(later):.1f} | {gen:.1f} | {dev:.0f} | {ram:.0f} | {len(rs)} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("COMFY_HOST", "http://127.0.0.1:8188"))
    p.add_argument("--out-dir", default="captures")
    p.add_argument("--cholpo", help="path to cholpo.exe (else CHOLPO_BIN or PATH)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "watch"):
        s = sub.add_parser(name)
        s.add_argument("--label", required=True)
        s.add_argument("--record", type=int, default=0, help="screen-record this many seconds per run with Cholpo")
        s.add_argument("--timeout", type=float, default=1800)
        s.add_argument("--note", default="")
    sub.choices["run"].add_argument("--workflow", required=True, help="API-format workflow JSON")
    sub.choices["run"].add_argument("--runs", type=int, default=3)
    sub.choices["run"].add_argument("--vary-seed", action="store_true", help="seed + run index, so later runs really generate")
    sub.choices["run"].add_argument("--free-first", action="store_true", help="unload models before run 1 (first-run number)")
    sub.choices["watch"].add_argument("--count", type=int, default=3)
    sub.add_parser("compare")
    a = p.parse_args()
    {"run": cmd_run, "watch": cmd_watch, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
