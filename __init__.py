"""Porosh: unified registration preserving existing workflow class IDs."""
from . import KSRegionalDetail, KSVideoDetail, KSMotionCheck, preparation, understanding, alpha_nodes, region_tracking, region_quality, video_repair_review, super_resolution, super_resolution_tiles, super_resolution_regions, photo_nodes, photo_recipe_node, portrait_nodes, photo_batch, photo_transfer, photo_cutout
NODE_CLASS_MAPPINGS={}
NODE_DISPLAY_NAME_MAPPINGS={}
for module in (KSRegionalDetail, KSVideoDetail, KSMotionCheck, preparation, understanding, alpha_nodes, region_tracking, region_quality, video_repair_review, super_resolution, super_resolution_tiles, super_resolution_regions, photo_nodes, photo_recipe_node, portrait_nodes, photo_batch, photo_transfer, photo_cutout):
    duplicate=set(NODE_CLASS_MAPPINGS)&set(module.NODE_CLASS_MAPPINGS)
    if duplicate: raise RuntimeError(f"Duplicate KS node IDs: {sorted(duplicate)}")
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)

for key,cls in NODE_CLASS_MAPPINGS.items():
    display=NODE_DISPLAY_NAME_MAPPINGS.get(key,key)
    NODE_DISPLAY_NAME_MAPPINGS[key]="Porosh "+(display[3:] if display.startswith("KS ") else display)

WEB_DIRECTORY = "./web"

# Only register HTTP routes in an actual ComfyUI server process.
try:
    from server import PromptServer
except ImportError:
    PromptServer = None
if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    from . import photo_routes

# Adaptive still-photo planner: registered on the next normal server startup.
from . import adaptive_photo
for _key, _cls in adaptive_photo.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError(f"Duplicate Porosh node registration: {_key}")
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k: 'Porosh ' + v for k, v in adaptive_photo.NODE_DISPLAY_NAME_MAPPINGS.items()})


# Independent Porosh aligned encoders; no bundled external H3 runtime.
from . import encoder_nodes
for _key, _cls in encoder_nodes.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh aligned encoder node "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k:"Porosh "+v for k,v in encoder_nodes.NODE_DISPLAY_NAME_MAPPINGS.items()})

# Character sheet built in Rust (porosh_native wheel); the node loads without the wheel and says what to install.
from . import native_sheet
for _key, _cls in native_sheet.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh node registration: "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k:"Porosh "+v for k,v in native_sheet.NODE_DISPLAY_NAME_MAPPINGS.items()})

# Text-only local LLM writing and explicit text export.
from . import film_writer
for _key, _cls in film_writer.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh node registration: "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k:"Porosh "+v for k,v in film_writer.NODE_DISPLAY_NAME_MAPPINGS.items()})

# Video Remix: optional backends load only when executed.
from . import ks_scene_splitter_node, video_remix_acceleration, remix_editing
for _module in (ks_scene_splitter_node, video_remix_acceleration, remix_editing):
    for _key, _cls in _module.NODE_CLASS_MAPPINGS.items():
        if _key in NODE_CLASS_MAPPINGS:
            raise RuntimeError("Duplicate Porosh node registration: "+_key)
        NODE_CLASS_MAPPINGS[_key] = _cls
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

from . import natural_video_finish
for _key, _cls in natural_video_finish.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh node registration: "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k:"Porosh "+v for k,v in natural_video_finish.NODE_DISPLAY_NAME_MAPPINGS.items()})

# Independent native Rupokar service, registered before catalog verification.
from . import Rupokar as _rupokar
for _key, _cls in _rupokar.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh Rupokar node " + _key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update(_rupokar.NODE_DISPLAY_NAME_MAPPINGS)

# Production shot orchestration and bounded compositing/matting.
from . import production_nodes
for _key, _cls in production_nodes.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh production node "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update(production_nodes.NODE_DISPLAY_NAME_MAPPINGS)

# Apply the same task catalog used by the Porosh tool guide after all registrations.
import json as _json
from pathlib import Path as _Path
_catalog = _json.loads((_Path(__file__).with_name("node_catalog.json")).read_text(encoding="utf-8"))
_categories = {n["id"]: n["category"] for g in _catalog for n in g["nodes"]}
if set(_categories) != set(NODE_CLASS_MAPPINGS) or len(_categories) != sum(len(g["nodes"]) for g in _catalog):
    raise RuntimeError("Porosh node catalog must match registered node IDs exactly")
for _key, _cls in NODE_CLASS_MAPPINGS.items():
    _cls.CATEGORY = _categories[_key]

# Run capture: per-node timing and memory of each run, read at /porosh/capture/*. Server process only.
try:
    from server import PromptServer as _CaptureServer
except ImportError:
    _CaptureServer = None
if _CaptureServer is not None and getattr(_CaptureServer, "instance", None) is not None:
    from . import run_capture
    run_capture.install(_CaptureServer.instance)
