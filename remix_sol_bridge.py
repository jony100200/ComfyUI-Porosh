"""Experimental composition of reference-row LoRA with existing Sol attention.
No global monkey patches. Call the existing Sol forward using an attention proxy
whose projections add only the upstream reference-row LoRA. Use the actual pruned
layout for exact conditioning sinks, and retain dense protected blocks.
"""
from types import SimpleNamespace

def projected_attention(attn, spans, lw, lm, codec):
    def qkv(x):
        y=attn.qkv_proj(x)
        if "qkv" in lm:
            inner=attn.heads*attn.head_dim
            for a,b in spans:
                d=lw["qkv_down"](x[a:b])
                off=0
                for j,up,scale,r in lm["qkv"]:
                    y[a:b,j*inner:(j+1)*inner]+=lw[up](d[:,off:off+r]).mul_(scale)
                    off+=r
        return y
    def out(x):
        y=attn.out_proj(x)
        if "out_down" in lm:
            for a,b in spans:
                y[a:b]+=codec._lora(x[a:b],lw["out_down"],lw["out_up"],lm["out_down"])
        return y
    return SimpleNamespace(heads=attn.heads,head_dim=attn.head_dim,q_norm=attn.q_norm,k_norm=attn.k_norm,qkv_proj=qkv,out_proj=out)

class ComposedBlock:
    def __init__(self, codec, sol, lora, patcher, index, schedule, dense, sol_log, *, min_tokens=4096):
        self.codec,self.sol,self.lora,self.patcher=codec,sol,lora,patcher
        self.index,self.schedule,self.dense,self.sol_log=index,schedule,dense,sol_log
        self.min_tokens=min_tokens
        self.dense_patch=codec.BlockPatch(lora,patcher,index)
    def models(self):return [self.patcher]
    def to(self,device_or_dtype):return self
    def __call__(self,args,extra):
        c=self.codec
        if self.index in self.dense:return self.dense_patch(args,extra)
        x,layout=args["img"],args["layout"]
        spans=c.ref_spans(layout)
        lm=self.lora.meta[self.index] if spans else {}
        # Apply Sol on all eligible blocks, including those with no adapter weights.
        lw=self.lora.blocks[self.index]
        block=extra.get("block") or args["transformer_options"]["codecopsd_blocks"][self.index]
        to=dict(args["transformer_options"])
        # Recompute from pruned positions; never use stale unpruned span.
        to.pop("sol_h3_video_span",None)
        span=next(((a,b) for a,b,k in layout.segments if k=="video"),None)
        if span is not None:to["sol_h3_video_span"]=span
        t_emb,mod_segments,rope_freqs=args["t_emb"],args["mod_segments"],args["rope_freqs"]
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=block.adaln_proj(t_emb)
        h=c.mm._mod_scale_shift(block.norm1(x),shift_msa,scale_msa,mod_segments)
        proxy=projected_attention(block.attn,spans,lw,lm,c)
        def fallback(x,rope_freqs=None,transformer_options=None):
            return c._attention(block.attn,x,rope_freqs,transformer_options or {},spans,lw,lm)
        forward=self.sol._make_sol_attention_forward(proxy,fallback,self.schedule.tau,self.min_tokens,True,self.sol_log,"diag",0.0,self.schedule.progress,False,False,"exact_kv_and_rows")
        x=c.mm._mod_gate(x,gate_msa,forward(h,rope_freqs=rope_freqs,transformer_options=to),mod_segments)
        h=c.mm._mod_scale_shift(block.norm2(x),shift_mlp,scale_mlp,mod_segments)
        return {"img":c.mm._mod_gate(x,gate_mlp,c._mlp(block.mlp,h,spans,lw,lm),mod_segments)}

def install(model,codec,sol,lora,patcher):
    """Compose on an unpatched model with its existing sigma shift. Strict opt-in."""
    import comfy.patcher_extension
    if sol.sol_attn is None:raise RuntimeError("Sol backend unavailable")
    clone=model.clone()
    sampling=clone.get_model_object("model_sampling")
    sched=sol._TauSchedule(.65,.35,"linear",float(sampling.percent_to_sigma(0.0)),float(sampling.percent_to_sigma(1.0)))
    dense=set(sol._parse_dense_blocks("0-2,47-49",len(lora.blocks)))
    log=sol._SolLog()
    clone.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,"codecopsd",codec.DropWrapper())
    for i in range(len(lora.blocks)):
        clone.set_model_patch_replace(ComposedBlock(codec,sol,lora,patcher,i,sched,dense,log),"dit","double_block",i)
    return clone
