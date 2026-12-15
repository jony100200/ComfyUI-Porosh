#!/usr/bin/env python3
"""Convert a ComfyUI UI workflow (.json with "nodes"/"links") to API format using the live server's /object_info,
so a community workflow runs unchanged (its own custom nodes, its own settings) from a script.

Hidden per-node state that front-end extensions keep in node.properties (e.g. Pixaroma's PromptEachState,
LongestSideState, SeedState, JoinState, SaveImageState) is passed as the matching hidden input.
UI-only nodes (notes, labels, timers: no outputs and not output nodes) are dropped.

  python ui_to_api.py workflow.json out.api.json --host http://127.0.0.1:8188 \
      --set "UNETLoader.unet_name=Flux/x.safetensors" --set "PixaromaLoadImageMini.image=BallerinaBunny.png"
"""
from __future__ import annotations

import argparse
import json
import urllib.request

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "BOOL"}
SEED_NAMES = {"seed", "noise_seed"}


def is_widget(spec) -> bool:
    kind = spec[0]
    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if opts.get("forceInput"):
        return False
    return isinstance(kind, list) or kind in WIDGET_TYPES or kind == "COMBO"


def convert(ui: dict, info: dict) -> dict:
    links = {l[0]: (str(l[1]), l[2]) for l in ui["links"]}  # link id -> (src node, src slot)
    api = {}
    for n in ui["nodes"]:
        cls = n["type"]
        spec = info.get(cls)
        if spec is None or n.get("mode") in (2, 4):  # unknown, muted or bypassed
            continue
        if not spec.get("output") and not spec.get("output_node"):
            continue
        linked = {i["name"]: links[i["link"]] for i in n.get("inputs", []) if i.get("link") is not None}
        inputs = {k: [s, slot] for k, (s, slot) in linked.items()}
        values = n.get("widgets_values")
        if isinstance(values, list):
            it = iter(values)
            order = list(spec["input"].get("required", {}).items()) + list(spec["input"].get("optional", {}).items())
            for name, sp in order:
                if not is_widget(sp):
                    continue
                try:
                    v = next(it)
                except StopIteration:
                    break
                if name not in inputs:
                    inputs[name] = v
                if name in SEED_NAMES or (sp[0] == "INT" and isinstance(sp[1], dict) and sp[1].get("control_after_generate")):
                    next(it, None)  # control_after_generate value
        hidden = spec["input"].get("hidden", {})
        props = {k.lower(): v for k, v in (n.get("properties") or {}).items()}
        for h in hidden:
            if not h.endswith("State"):
                continue
            stem = h[:-5].lower()
            v = props.get(h.lower()) or props.get(stem + "state") or next(
                (pv for pk, pv in props.items() if pk.endswith("state") and stem in pk), None)
            if v is None and isinstance(values, list):  # some nodes keep state in their widget value
                v = next((x for x in values if isinstance(x, dict)), None)
            if isinstance(v, dict) and "rows" in v and "prompts" not in v:
                # Pixaroma Prompt Each: the front end sends enabled rows as "prompts" at queue time.
                v = dict(v, prompts=[r.get("text", "") for r in v["rows"] if r.get("enabled", True)])
            if v is not None:
                inputs[h] = v if isinstance(v, str) else json.dumps(v)
        api[str(n["id"])] = {"class_type": cls, "inputs": inputs, "_meta": {"title": n.get("title") or cls}}
    # drop links to nodes we removed
    for node in api.values():
        for k, v in list(node["inputs"].items()):
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in api and v[0].isdigit():
                del node["inputs"][k]
    return api


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workflow")
    ap.add_argument("out")
    ap.add_argument("--host", default="http://127.0.0.1:8188")
    ap.add_argument("--set", action="append", default=[], help="Class.input=value (all nodes of that class)")
    a = ap.parse_args()
    ui = json.load(open(a.workflow, encoding="utf-8"))
    info = json.load(urllib.request.urlopen(a.host.rstrip("/") + "/object_info", timeout=60))
    api = convert(ui, info)
    for s in a.set:
        key, val = s.split("=", 1)
        cls, name = key.rsplit(".", 1)
        try:
            val = json.loads(val)
        except ValueError:
            pass
        for node in api.values():
            if node["class_type"] == cls:
                node["inputs"][name] = val
    json.dump(api, open(a.out, "w", encoding="utf-8"), indent=1)
    print(a.out, len(api), "nodes:", ", ".join(sorted({v["class_type"] for v in api.values()})))


if __name__ == "__main__":
    main()
