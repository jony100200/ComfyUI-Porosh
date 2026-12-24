"""Workflow loader for explicitly pinned local encoder routes."""
from dataclasses import dataclass
import json
from pathlib import Path

if __package__:
    from .encoder_routes import load_h3_text_conditioner, load_krea2_conditioner
    from .gemma_h3_route import load_gemma_h3_conditioner
    from ..ReferenceLibrary.reference_manifest import EncoderIdentity, relative_source, require_digest, source_path
    from ..ReferenceLibrary.reference_tensor_cache import TensorCache
else:
    from Encoders.encoder_routes import load_h3_text_conditioner, load_krea2_conditioner
    from Encoders.gemma_h3_route import load_gemma_h3_conditioner
    from ReferenceLibrary.reference_manifest import EncoderIdentity, relative_source, require_digest, source_path
    from ReferenceLibrary.reference_tensor_cache import TensorCache


ROUTE_FOLDER = "porosh_encoder_routes"
ROUTES = {
    "krea2-text": ("krea2", load_krea2_conditioner),
    "h3-image-text": ("h3-image", load_h3_text_conditioner),
    "h3-video-text": ("h3-video", load_h3_text_conditioner),
    "h3-video-gemma-ridge": ("h3-video", load_gemma_h3_conditioner),
    "h3-image-gemma-ridge": ("h3-image", load_gemma_h3_conditioner),
}


@dataclass(frozen=True)
class RouteSpec:
    route: str
    donor: str
    donor_sha256: str
    key: str
    key_sha256: str
    target: EncoderIdentity


def read_route(path):
    with path.open("rb") as file:
        payload = file.read(16385)
    if len(payload) > 16384:
        raise ValueError("Encoder route exceeds 16 KiB")
    config = json.loads(payload)
    if (not isinstance(config, dict)
            or set(config) != {"version", "route", "donor", "donor_sha256", "key", "key_sha256", "target"}
            or type(config["version"]) is not int or config["version"] != 1
            or not isinstance(config["route"], str) or config["route"] not in ROUTES):
        raise ValueError("Unsupported Porosh encoder route")
    target = config["target"]
    if not isinstance(target, dict) or set(target) != {"family", "weights", "configuration"}:
        raise ValueError("A complete encoder target identity is required")
    identity = EncoderIdentity(**target)
    if identity.family != ROUTES[config["route"]][0]:
        raise ValueError("Route and target encoder family disagree")
    donor, key = relative_source(config["donor"]), relative_source(config["key"])
    if Path(donor).suffix.lower() != ".safetensors" or Path(key).suffix.lower() != ".safetensors":
        raise ValueError("Donor and key must be local safetensors files")
    return RouteSpec(config["route"], donor, require_digest(config["donor_sha256"]),
                     key, require_digest(config["key_sha256"]), identity)


def _folders():
    import folder_paths
    roots, extensions = folder_paths.folder_names_and_paths.get(ROUTE_FOLDER, ([], set()))
    default = str(Path(folder_paths.models_dir) / ROUTE_FOLDER)
    folder_paths.folder_names_and_paths[ROUTE_FOLDER] = (list(dict.fromkeys([*roots, default])), extensions | {".json"})
    return folder_paths


def _registered_file(folders, registry, name):
    name = relative_source(name.replace("\\", "/"))
    for root in folders.get_folder_paths(registry):
        try:
            return source_path(root, name)
        except (FileNotFoundError, ValueError):
            continue
    raise FileNotFoundError(f"{name} is missing from the registered {registry} folders")


def _resolve(name):
    folders = _folders()
    config_path = _registered_file(folders, ROUTE_FOLDER, name)
    if config_path.suffix.lower() != ".json":
        raise ValueError("Expected a Porosh encoder route JSON file")
    config = read_route(config_path)
    key_path = source_path(config_path.parent, config.key)
    donor_path = _registered_file(folders, "text_encoders", config.donor)
    return folders, config_path, config, donor_path, key_path


class PoroshLoadAlignedEncoder:
    CATEGORY = "Porosh/04 Specialist"
    FUNCTION = "load"
    RETURN_TYPES = ("CLIP",)
    DESCRIPTION = "Load an explicitly pinned local text encoder route for standard text encoding nodes."

    @classmethod
    def INPUT_TYPES(cls):
        folders = _folders()
        return {"required": {"route_file": (folders.get_filename_list(ROUTE_FOLDER),),
                             "projection_device": (["cpu", "accelerator"], {"default": "cpu"})}}

    @classmethod
    def IS_CHANGED(cls, route_file, projection_device):
        _, path, config, donor, key = _resolve(route_file)
        files = []
        sources = [path, donor, key]
        if config.route.endswith('gemma-ridge'):
            sources.append(key.parent / 'h3_qwen_tokenizer.json')
        for source in sources:
            stat = source.stat()
            files.append((str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
        return tuple(files)

    def load(self, route_file, projection_device):
        if projection_device not in ("cpu", "accelerator"):
            raise ValueError("Unknown projection device")
        folders, _, config, donor, key = _resolve(route_file)
        device = "cpu"
        if projection_device == "accelerator":
            from comfy.model_management import get_torch_device
            device = get_torch_device()
            if device.type not in ("xpu", "cuda"):
                raise ValueError("The active ComfyUI device needs XPU or CUDA projection support")
        cache = TensorCache(Path(folders.get_user_directory()) / "porosh" / "conditioning")
        loader = ROUTES[config.route][1]
        return (loader(donor, config.donor_sha256, config.target, key, config.key_sha256,
                       cache, projection_device=device),)


NODE_CLASS_MAPPINGS = {"PoroshLoadAlignedEncoder": PoroshLoadAlignedEncoder}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshLoadAlignedEncoder": "Load Aligned Encoder"}
