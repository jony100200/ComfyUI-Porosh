"""Independent bounded token-span planner.

Compile geometry once; apply to arbitrary hidden-state batches. Exact UTF-8
overlap fractions. No dense token-by-token matrix or per-token tensor objects.
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True, slots=True)
class SpanPlan:
    donor_count: int
    target_count: int
    indices: tuple
    groups: tuple
    weights: tuple
    mode: str

def compile_span_plan(donor_spans, target_spans, max_rows=262144):
    d, t = tuple(donor_spans), tuple(target_spans)
    if not 0 < len(d) <= max_rows or not 0 < len(t) <= max_rows:
        raise ValueError("Invalid token span count")
    for seq in (d, t):
        end = 0
        for start, stop in seq:
            if type(start) is not int or type(stop) is not int or not end <= start < stop:
                raise ValueError("Token byte spans must be sorted and non-overlapping")
            end = stop
    if d == t:
        return SpanPlan(len(d), len(t), (), (), (), "identity")
    ix, groups, weights = [], [], []
    j = 0
    for k, (left, right) in enumerate(t):
        pos = left
        while j < len(d) and d[j][1] <= pos:
            j += 1
        while pos < right:
            if j == len(d) or d[j][0] > pos:
                raise ValueError("Donor byte spans do not cover the target token")
            nxt = min(right, d[j][1])
            ix.append(j)
            groups.append(k)
            weights.append((nxt-pos)/(right-left))
            pos = nxt
            if pos == d[j][1]:
                j += 1
    mode = "gather" if len(ix) == len(t) and all(w == 1 for w in weights) else "reduce"
    return SpanPlan(len(d), len(t), tuple(ix), tuple(groups), tuple(weights), mode)

def apply_span_plan(states, plan, *, work_bytes=256*1024**2, tile_bytes=8*1024**2):
    import torch
    if (not isinstance(plan, SpanPlan) or not isinstance(states, torch.Tensor)
            or states.ndim not in (2,3) or not states.is_floating_point()
            or states.layout != torch.strided or states.shape[-2] != plan.donor_count
            or not 0 < states.shape[-1] <= 8192 or type(work_bytes) is not int
            or type(tile_bytes) is not int or min(work_bytes,tile_bytes) <= 0):
        raise ValueError("Unsupported token states or work budget")
    row = math.prod(states.shape[:-2])*states.shape[-1]*4
    out_bytes = row*plan.target_count
    # Budget includes result and transfer/index scratch, not the caller's input.
    if row <= 0 or out_bytes > work_bytes:
        raise ValueError("Token alignment exceeds work budget")
    with torch.inference_mode():
        if plan.mode == "identity":
            out=states.to(dtype=torch.float32,copy=True)
        elif plan.mode == "gather":
            if out_bytes + 8*plan.target_count > work_bytes:
                raise ValueError("Token gather exceeds work budget")
            # Convert first only when this avoids holding a second complete gather.
            if states.dtype == torch.float32:
                out=states.index_select(-2,torch.tensor(plan.indices,device=states.device,dtype=torch.long))
            else:
                out=torch.empty((*states.shape[:-2],plan.target_count,states.shape[-1]),device=states.device,dtype=torch.float32)
                chunk=max(1,min(tile_bytes,work_bytes-out_bytes)//(row*2+8))
                if work_bytes-out_bytes < row*2+8:
                    raise ValueError("Token gather scratch exceeds work budget")
                for begin in range(0,plan.target_count,chunk):
                    end=min(begin+chunk,plan.target_count)
                    idx=torch.tensor(plan.indices[begin:end],device=states.device,dtype=torch.long)
                    out[...,begin:end,:].copy_(states.index_select(-2,idx))
        elif plan.mode == "reduce":
            scratch=work_bytes-out_bytes
            per_edge=row*2+20
            if scratch<per_edge:raise ValueError("Token overlap scratch exceeds work budget")
            chunk=max(1,min(scratch,tile_bytes)//per_edge)
            out=torch.zeros((*states.shape[:-2],plan.target_count,states.shape[-1]),device=states.device,dtype=torch.float32)
            for begin in range(0,len(plan.indices),chunk):
                end=min(begin+chunk,len(plan.indices))
                idx=torch.tensor(plan.indices[begin:end],device=states.device,dtype=torch.long)
                dst=torch.tensor(plan.groups[begin:end],device=states.device,dtype=torch.long)
                weight=torch.tensor(plan.weights[begin:end],device=states.device,dtype=torch.float32).unsqueeze(-1)
                values=states.index_select(-2,idx).float().mul_(weight)
                out.index_add_(-2,dst,values)
        else:
            raise ValueError("Unknown token plan mode")
        if out.device.type=="cpu":
            lo,hi=torch.aminmax(out)
            ok=(torch.isfinite(lo)&torch.isfinite(hi)).item()
        else:
            ok=torch.isfinite(out).all().item()
        if not ok:raise ValueError("Nonfinite alignment values")
        return out
