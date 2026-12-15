"""Deterministic per-shot crop planning from external subject masks."""
import math
import torch


def plan_boxes(masks, context, mode, smoothing=.8):
    """Contain each observed mask, damp unnecessary centre/scale changes.

    Missing detections hold the previous crop (or first valid crop at start).
    This is geometry planning, not an identity tracker. Split hard cuts first.
    """
    n, h, w = masks.shape
    if mode not in ("tracked", "adaptive"):
        raise ValueError("Unknown crop mode")
    if not 0 <= context <= 1 or not 0 <= smoothing <= 1:
        raise ValueError("Invalid context or smoothing")
    observed = []
    for mask in masks:
        support = mask > .1
        ys = torch.where(support.any(dim=1))[0]
        xs = torch.where(support.any(dim=0))[0]
        if not ys.numel():
            observed.append(None)
            continue
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1])+1, int(ys[0]), int(ys[-1])+1
        pad = math.ceil(max(x1-x0, y1-y0)*context)
        observed.append((max(0,x0-pad), max(0,y0-pad), min(w,x1+pad), min(h,y1+pad)))
    valid = [b for b in observed if b is not None]
    if not valid:
        raise ValueError("No foreground mask; select or track character first")
    fixed_w = max(b[2]-b[0] for b in valid)
    fixed_h = max(b[3]-b[1] for b in valid)
    # Keep a common canvas aspect ratio. Square crops are conservative and
    # give tiny faces the same working resolution without stretching pixels.
    side = min(max(fixed_w,fixed_h), max(w,h))
    previous = None
    boxes = []
    for b in observed:
        if b is None and previous is not None:
            boxes.append(previous)
            continue
        b = b or valid[0]
        bw,bh = b[2]-b[0],b[3]-b[1]
        required = max(bw,bh)
        if mode == "tracked":
            extent = side
        elif previous is None:
            extent = required
        else:
            old = max(previous[2]-previous[0],previous[3]-previous[1])
            extent = max(required, math.ceil(smoothing*old+(1-smoothing)*required))
        cw,ch = min(w,extent),min(h,extent)
        # Pick the closest position to the previous crop that contains b.
        # Small movement inside the crop does not cause camera jitter.
        px = (b[0]+b[2]-cw)//2 if previous is None else (previous[0]+previous[2]-cw)//2
        py = (b[1]+b[3]-ch)//2 if previous is None else (previous[1]+previous[3]-ch)//2
        x = min(max(px,max(0,b[2]-cw)),min(b[0],w-cw))
        y = min(max(py,max(0,b[3]-ch)),min(b[1],h-ch))
        previous = (x,y,x+cw,y+ch)
        boxes.append(previous)
    return tuple(boxes), sum(b is None for b in observed)
