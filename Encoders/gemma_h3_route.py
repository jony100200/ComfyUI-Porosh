"""Independent Gemma E2B -> H3 text conditioning.

Uses the native Gemma CLIP, public tensor data and UTF-8 span geometry.
This experimental ridge-only route is deliberately not a speech/vision LoRA
replacement. It rejects reference modalities and ambiguous token offsets.
"""
from pathlib import Path
import json
if __package__:
    from .encoder_alignment import AlignmentMap, _finite
    from .conditioning_cache import AlignedCLIP
    from .encoder_identity import admit_encoder
    from ..ReferenceLibrary.reference_manifest import file_digest, digest, require_digest
    from .token_span_plan import compile_span_plan, apply_span_plan
else:
    from Encoders.encoder_alignment import AlignmentMap, _finite
    from Encoders.conditioning_cache import AlignedCLIP
    from Encoders.encoder_identity import admit_encoder
    from ReferenceLibrary.reference_manifest import file_digest, digest, require_digest
    from Encoders.token_span_plan import compile_span_plan, apply_span_plan

# The data key describes HF hidden-state positions, including position zero.
# Native Comfy Gemma returns requested positive tap positions in ascending order.
KEY_TAPS = (0,34,32,29,22,15)
NATIVE_TAPS = tuple(sorted(KEY_TAPS))
WIDTH = 1536
TARGET_WIDTH = 5120
TOKEN_SHA = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
CONTRACT = "h3-gemma-ridge-v2-raw-byte-overlap-no-donor-bos"

def byte_spans(text, offsets):
    prefix=[0]
    for c in text:
        prefix.append(prefix[-1]+len(c.encode("utf-8")))
    spans=[]
    prev=0
    for a,b in offsets:
        if not (type(a) is int and type(b) is int and prev==a<b<=len(text)):
            raise ValueError("Tokenizer offsets are ambiguous or omit text")
        spans.append((prefix[a],prefix[b]))
        prev=b
    if prev!=len(text) or not spans:
        raise ValueError("Token offsets do not cover complete prompt")
    return spans

def read_gemma_affine(path, expected_sha256, donor, target):
    """Prepare a single affine matrix directly in native tap order."""
    import torch
    from safetensors import safe_open
    path=Path(path).resolve(strict=True)
    require_digest(expected_sha256)
    st=path.stat()
    if st.st_size>128*1024**2 or file_digest(path,128*1024**2)!=expected_sha256:
        raise ValueError("Gemma key fingerprint mismatch")
    with safe_open(str(path),framework="pt",device="cpu") as f:
        meta=f.metadata() or {}
        if (meta.get("version")!="v6_bos_exact_8k" or meta.get("alignment")!="char_overlap_qwen"
                or json.loads(meta.get("donor_layers","[]"))!=[0,-2,-4,-7,-14,-21]
                or set(f.keys())!={"R","scale","donor_mean","target_mean"}):
            raise ValueError("Unsupported Gemma key contract")
        shape=(len(KEY_TAPS)*WIDTH,TARGET_WIDTH)
        for name,size in (("R",shape),("donor_mean",(shape[0],)),("target_mean",(shape[1],)),("scale",())):
            if tuple(f.get_slice(name).get_shape())!=size:
                raise ValueError("Gemma key tensor geometry mismatch")
        with torch.inference_mode():
            scale=f.get_tensor("scale")
            if scale.dtype!=torch.float32 or not torch.isfinite(scale).item():
                raise ValueError("Invalid key scale")
            means=f.get_tensor("donor_mean");target_mean=f.get_tensor("target_mean")
            _finite(means);_finite(target_mean)
            if means.dtype!=torch.float32 or target_mean.dtype!=torch.float32:
                raise ValueError("Unsupported key mean precision")
            w=torch.empty(shape,dtype=torch.float32)
            mx=torch.empty(shape[0],dtype=torch.float32)
            for i,layer in enumerate(NATIVE_TAPS):
                j=KEY_TAPS.index(layer)
                a=slice(j*WIDTH,(j+1)*WIDTH)
                b=slice(i*WIDTH,(i+1)*WIDTH)
                block=f.get_slice("R")[a,:]
                if block.dtype!=torch.float16:raise ValueError("Unsupported key weight precision")
                _finite(block)
                w[b].copy_(block).mul_(scale)
                mx[b].copy_(means[a])
            bias=torch.addmv(target_mean,w.T,mx,alpha=-1)
    after=path.stat()
    if (st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns,after.st_ino):
        raise ValueError("Key changed during preparation")
    return AlignmentMap(donor,target,w,bias,CONTRACT,key_digest=expected_sha256)

class GemmaH3TextCLIP(AlignedCLIP):
    def __init__(self,clip,binding,cache,alignment,target_tokenizer,device=None):
        opts={} if device is None else {"device":device}
        super().__init__(clip,binding,cache,alignment,**opts)
        self.target_tokenizer=target_tokenizer

    def tokenize(self,text,return_word_ids=False,*,images=(),minimax_ref_items=(),picture_label=None,**kwargs):
        if return_word_ids or (images is not None and len(images)) or minimax_ref_items or kwargs:
            raise ValueError("Gemma ridge route supports raw text only, no reference modalities")
        if not isinstance(text,str) or not text.strip() or len(text.encode("utf-8"))>65536:
            raise ValueError("Invalid text prompt")
        if any(x in text for x in ("<|","<d>","</d>","<Picture ","<Audio ","<Video ")):
            raise ValueError("Special/reference tokens are not supported by this route")
        self.binding.require(self.clip)
        tok=self.clip.tokenizer.gemma4.tokenizer.tokenizer
        donor=tok.encode(text,add_special_tokens=False)
        target=self.target_tokenizer.encode(text,add_special_tokens=False)
        ds=byte_spans(text,donor.offsets);ts=byte_spans(text,target.offsets)
        # Use the exact admitted token IDs, one explicit Gemma start token.
        native={"gemma4":[[(2,1.0)]+[(i,1.0) for i in donor.ids]]}
        return {"native":native,"donor_spans":ds,"target_spans":ts,"target_ids":list(target.ids)}

    def _encode(self,tokens,*args,**kwargs):
        import torch
        if args or kwargs or type(tokens) is not dict or set(tokens)!={"native","donor_spans","target_spans","target_ids"}:
            raise ValueError("Unsupported Gemma conditioning request")
        plan=compile_span_plan(tokens["donor_spans"],tokens["target_spans"])
        rows=self.clip.encode_from_tokens_scheduled(tokens["native"])
        if len(rows)!=1:raise ValueError("Expected a single native Gemma conditioning row")
        states,metadata=rows[0]
        if tuple(states.shape)!=(1,len(NATIVE_TAPS),plan.donor_count+1,WIDTH):
            raise ValueError(f"Unexpected native Gemma tap geometry {tuple(states.shape)}; expected (1, {len(NATIVE_TAPS)}, {plan.donor_count+1}, {WIDTH})")
        if set(metadata)-{"pooled_output","attention_mask"}:
            raise ValueError("Unverified Gemma metadata")
        mask=metadata.get("attention_mask")
        if mask is not None and not bool(mask.all()):raise ValueError("Unexpected Gemma padding")
        # Donor BOS has no target byte span. This is an independent approximation,
        # not the external key's token-zero or speech adapter behavior.
        source_device=states.device
        projected_device=self.alignment.weight.device
        aligned=apply_span_plan(states[0,:,1:,:].to(projected_device),plan)
        packed=aligned.transpose(0,1).reshape(1,plan.target_count,len(NATIVE_TAPS)*WIDTH)
        out=self.alignment.apply(packed,self.alignment.donor,self.alignment.target,CONTRACT).to(source_device)
        return [[out,{"minimax_token_tags":torch.ones(plan.target_count,dtype=torch.long,device=out.device),
                      "pooled_output":None}]]

def configure_native_taps(clip):
    """Select taps on this exclusively owned native Gemma wrapper.

    Gemma defaults to 'all'. SDClipModel intentionally ignores layer changes
    while that default is active. Set the owned wrapper's reset defaults as
    well as the outer CLIP selection; do not monkeypatch the shared runtime.
    """
    model = clip.cond_stage_model.gemma4
    if model.num_layers != 35 or model.layer_norm_hidden_state:
        raise ValueError("Unexpected Gemma E2B layer contract")
    defaults = model.options_default
    if len(defaults) != 3 or defaults[0] != "all":
        raise ValueError("Unexpected native Gemma defaults")
    model.options_default = (list(NATIVE_TAPS), None, defaults[2])
    model.reset_clip_options()
    clip.clip_layer(list(NATIVE_TAPS))
    return clip

def load_gemma_h3_conditioner(donor_path,donor_sha256,target,key_path,key_sha256,cache,*,projection_device="cpu",load_clip=None):
    from tokenizers import Tokenizer
    if target.family not in ("h3-image","h3-video"):
        raise ValueError("H3 target required")
    target_path=Path(key_path).parent/"h3_qwen_tokenizer.json"
    if file_digest(target_path,32*1024**2)!=TOKEN_SHA:
        raise ValueError("Pinned Qwen target tokenizer mismatch")
    if target.configuration!=digest({"contract":"h3-raw-qwen32b-text-50-unnormalized","tokenizer":TOKEN_SHA}):
        raise ValueError("Target tokenizer/configuration mismatch")
    if load_clip is None:
        from comfy import sd
        load_clip=lambda p:sd.load_clip([str(p)],clip_type=sd.CLIPType.LTXV)
    def loader(paths):
        return configure_native_taps(load_clip(paths["weights"]))
    clip,binding=admit_encoder("gemma4-e2b",{"weights":donor_path,"target_tokenizer":target_path},
        {"route":CONTRACT,"native_taps":list(NATIVE_TAPS)},loader,
        component_hashes={"weights":donor_sha256,"target_tokenizer":TOKEN_SHA})
    projection=read_gemma_affine(key_path,key_sha256,binding.identity,target)
    return GemmaH3TextCLIP(clip,binding,cache,projection.on_device(projection_device),Tokenizer.from_file(str(target_path)))
