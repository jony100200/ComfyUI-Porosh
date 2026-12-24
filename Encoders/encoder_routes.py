"""Architecture-specific contracts for admitted Porosh encoder routes."""
import json

if __package__:
    from .conditioning_cache import AlignedCLIP
    from .encoder_alignment import import_alignment_key
    from .encoder_identity import admit_encoder
else:
    from Encoders.conditioning_cache import AlignedCLIP
    from Encoders.encoder_alignment import import_alignment_key
    from Encoders.encoder_identity import admit_encoder


class Krea2AlignedCLIP(AlignedCLIP):
    def __init__(self, clip, binding, cache, alignment, template):
        super().__init__(clip, binding, cache, alignment, passthrough=("attention_mask", "pooled_output"))
        self.template = template

    def tokenize(self, text, return_word_ids=False, **kwargs):
        if kwargs:
            raise ValueError("This Krea 2 route is calibrated for text prompts")
        if not text.lstrip().startswith("<|im_start|>"):
            text = self.template.replace("{prompt}", text)
        return super().tokenize(text, return_word_ids=return_word_ids)

    def _prepare_row(self, states, metadata, tokens):
        if len(tokens) != 1 or len(next(iter(tokens.values()))) != 1:
            raise ValueError("Expected one Krea 2 token stream")
        pairs = next(iter(tokens.values()))[0]
        # The pinned Qwen3.5 template puts the user prompt after its system turn.
        starts = [i for i, (token, *_) in enumerate(pairs) if type(token) is int and token == 248045]
        if len(starts) < 2 or [p[0] for p in pairs[starts[1]+1:starts[1]+3]] != [846, 198]:
            raise ValueError("Krea 2 template user prefix was not found")
        cut = starts[1] + 3
        if states.ndim != 4 or not cut < states.shape[2]:
            raise ValueError("Krea 2 text encoder did not return its calibrated taps")
        metadata = dict(metadata)
        if "attention_mask" in metadata:
            mask = metadata.pop("attention_mask")[..., cut:]
            if not bool(mask.all()):
                metadata["attention_mask"] = mask
        return states[:, :, cut:], metadata


def load_krea2_conditioner(donor_path, donor_sha256, target, key_path, key_sha256, cache, *,
                           projection_device="cpu", load_clip=None):
    """Build the Qwen3.5-2B text route. Use a dedicated Comfy CLIP owned by this route."""
    from safetensors import safe_open
    if target.family != "krea2":
        raise ValueError("Krea 2 target identity required")
    with safe_open(str(key_path), framework="pt", device="cpu") as header:
        metadata = header.metadata() or {}
    layers = list(range(1, 24, 2))
    output_layers = list(range(2, 36, 3))
    expected = {
        "plato.format_version": "1", "plato.target_preset": "krea2",
        "plato.source_model": "qwen3.5_2b_bf16",
        "plato.target_model": "qwen3vl_4b_bf16",
        "plato.source_layer": json.dumps(layers), "plato.target_layer": json.dumps(output_layers),
        "plato.source_layer_norm": "false", "plato.target_layer_norm": "false",
        "plato.flatten_layers": "true", "plato.strip_prompt": "false",
        "plato.strip_prefix_mode": "krea2_user", "plato.d_source": "2048", "plato.d_target": "2560",
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Key does not match the Krea 2 Qwen3.5-2B text route")
    template = metadata.get("plato.source_template", "")
    if template.count("{prompt}") != 1 or not template.startswith("<|im_start|>system"):
        raise ValueError("Unrecognized Krea 2 prompt template")
    expected["plato.source_template"] = template

    route = "krea2-qwen35-text-1"
    clip, binding = _load_qwen35(donor_path, donor_sha256, layers, route, load_clip)
    projection = import_alignment_key(key_path, key_sha256, binding.identity, target, route, expected)
    return Krea2AlignedCLIP(clip, binding, cache, projection.on_device(projection_device), template)


class H3TextAlignedCLIP(AlignedCLIP):
    def tokenize(self, text, return_word_ids=False, *, images=(), minimax_ref_items=(),
                 picture_label=None, **kwargs):
        if (images is not None and len(images)) or minimax_ref_items or kwargs:
            raise ValueError("The H3 ridge route requires text without visual or audio references")
        if not text or text.lstrip().startswith("<|im_start|>"):
            raise ValueError("The H3 ridge route requires raw nonempty prompt text")
        return super().tokenize(text, return_word_ids=return_word_ids, llama_template="{}")

    def _prepare_row(self, states, metadata, tokens):
        # The text-only H3 target consumes no donor-specific pooled state or mask.
        if states.ndim != 3:
            raise ValueError("H3 text alignment requires one calibrated donor layer")
        mask = metadata.get("attention_mask")
        if mask is not None and not bool(mask.all()):
            raise ValueError("H3 text alignment requires an unpadded prompt")
        return states, {k: v for k, v in metadata.items() if k not in ("attention_mask", "pooled_output")}

    def _finish_row(self, states, metadata):
        import torch
        metadata["minimax_token_tags"] = torch.ones(states.shape[:2], dtype=torch.long, device=states.device)
        metadata["pooled_output"] = states.new_zeros((states.shape[0], states.shape[-1]))
        return [states, metadata]


def load_h3_text_conditioner(donor_path, donor_sha256, target, key_path, key_sha256, cache, *,
                             projection_device="cpu", load_clip=None):
    """Build the published H3 32B ridge route for raw text and no token-zero override."""
    if target.family not in ("h3-image", "h3-video"):
        raise ValueError("H3 32B image or video target identity required")
    route = "minimax-h3-32b-qwen35-text-1"
    expected = {"format": "platos_key_v3_streaming_ridge", "donor_model": "Qwen/Qwen3.5-2B",
                "donor_layer": "-1", "target_layer": "50_unnormalized", "align_mode": "token_span",
                "d_donor": "2048", "d_target": "5120", "quantized_extraction": "bf16"}
    clip, binding = _load_qwen35(donor_path, donor_sha256, -1, route, load_clip)
    projection = import_alignment_key(key_path, key_sha256, binding.identity, target, route, expected)
    return H3TextAlignedCLIP(clip, binding, cache, projection.on_device(projection_device))


def _load_qwen35(donor_path, donor_sha256, layers, route, load_clip):
    if load_clip is None:
        from comfy import sd
        load_clip = lambda path: sd.load_clip([str(path)], clip_type=sd.CLIPType.QWEN_IMAGE)

    def loader(paths):
        clip = load_clip(paths["weights"])
        clip.clip_layer(layers)
        return clip

    return admit_encoder("qwen35-2b", {"weights": donor_path}, {"route": route, "layers": layers},
                         loader, component_hashes={"weights": donor_sha256})
