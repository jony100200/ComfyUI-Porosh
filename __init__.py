"""Porosh: unified registration preserving existing workflow class IDs."""
from . import KSRegionalDetail, KSVideoDetail, KSMotionCheck
from .PromptAndDirector import preparation, understanding, film_writer, production_nodes
from .AlphaStudio import alpha_nodes
from .VideoFinish import region_tracking, region_quality, video_repair_review, natural_video_finish
from .SuperResolution import super_resolution, super_resolution_tiles, super_resolution_regions
from .PhotoStudio import photo_nodes, photo_recipe_node, photo_batch, photo_transfer, photo_cutout, adaptive_photo
from .PortraitFinish import portrait_nodes, native_sheet
from .Encoders import encoder_nodes
from .VideoRemix import ks_scene_splitter_node, video_remix_acceleration, remix_editing
from . import Rupokar as _rupokar

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _module in (
    KSRegionalDetail,
    KSVideoDetail,
    KSMotionCheck,
    preparation,
    understanding,
    alpha_nodes,
    region_tracking,
    region_quality,
    video_repair_review,
    super_resolution,
    super_resolution_tiles,
    super_resolution_regions,
    photo_nodes,
    photo_recipe_node,
    portrait_nodes,
    photo_batch,
    photo_transfer,
    photo_cutout,
):
    _duplicate = set(NODE_CLASS_MAPPINGS) & set(_module.NODE_CLASS_MAPPINGS)
    if _duplicate:
        raise RuntimeError(f"Duplicate KS node IDs: {sorted(_duplicate)}")
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

for _key, _cls in NODE_CLASS_MAPPINGS.items():
    _display = NODE_DISPLAY_NAME_MAPPINGS.get(_key, _key)
    NODE_DISPLAY_NAME_MAPPINGS[_key] = "Porosh " + (_display[3:] if _display.startswith("KS ") else _display)

WEB_DIRECTORY = "./web"

try:
    from server import PromptServer
except ImportError:
    PromptServer = None
if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    from .PhotoStudio import photo_routes  # noqa: F401

for _module in (adaptive_photo, encoder_nodes, native_sheet, film_writer, natural_video_finish):
    for _key, _cls in _module.NODE_CLASS_MAPPINGS.items():
        if _key in NODE_CLASS_MAPPINGS:
            raise RuntimeError(f"Duplicate Porosh node registration: {_key}")
        NODE_CLASS_MAPPINGS[_key] = _cls
    NODE_DISPLAY_NAME_MAPPINGS.update({k: "Porosh " + v for k, v in _module.NODE_DISPLAY_NAME_MAPPINGS.items()})

for _module in (ks_scene_splitter_node, video_remix_acceleration, remix_editing, _rupokar, production_nodes):
    for _key, _cls in _module.NODE_CLASS_MAPPINGS.items():
        if _key in NODE_CLASS_MAPPINGS:
            raise RuntimeError(f"Duplicate Porosh node registration: {_key}")
        NODE_CLASS_MAPPINGS[_key] = _cls
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

# Apply the same task catalog used by the Porosh tool guide after all registrations.
import json as _json
from pathlib import Path as _Path

_catalog = _json.loads((_Path(__file__).with_name("node_catalog.json")).read_text(encoding="utf-8"))
_categories = {n["id"]: n["category"] for g in _catalog for n in g["nodes"]}
if set(_categories) != set(NODE_CLASS_MAPPINGS) or len(_categories) != sum(len(g["nodes"]) for g in _catalog):
    raise RuntimeError("Porosh node catalog must match registered node IDs exactly")
for _key, _cls in NODE_CLASS_MAPPINGS.items():
    _cls.CATEGORY = _categories[_key]

if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    from .core import run_capture
    run_capture.install(PromptServer.instance)
