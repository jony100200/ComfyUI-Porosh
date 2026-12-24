"""Graph adapter for the same CPU recipe used by Photo Studio."""
import json
import torch
import numpy as np
from .photo_edit import apply_recipe,rgb_photo,validate_photo,parse_recipe
from ..AlphaStudio.alpha_nodes import _rgb, _opacity, _outputs

class PoroshPhotoRecipe:
    CATEGORY = "Porosh/05 Photo Studio"
    DESCRIPTION = "Apply a versioned Photo Studio recipe to one image or a bounded same-geometry colour batch. Selection white=edit, opacity white=keep. CPU only."
    RETURN_TYPES = ("IMAGE","MASK","IMAGE","MASK","STRING")
    RETURN_NAMES = ("rgb","foreground_opacity","rgba","selection","report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),
            "recipe":("STRING",{"multiline":True,"default":'{"version":1,"ops":[]}'})},
            "optional":{"selection":("MASK",),"foreground_opacity":("MASK",),"donor":("IMAGE",),"reference":("MASK",)}}

    def run(self,image,recipe,selection=None,foreground_opacity=None,donor=None,reference=None):
        if isinstance(image,torch.Tensor) and image.ndim==4 and image.shape[0]>1:
            n,h,w,c=image.shape
            if c not in (3,4) or not image.is_floating_point() or n>900 or not 0<h*w<=4194304 or n*h*w*36>768*1024**2:
                raise ValueError("Recipe batch exceeds geometry or memory budget")
            if any(o.get("op") not in ("adjust","curves","color_balance","filter","lut","preset") for o in parse_recipe(recipe)):
                raise ValueError("Batch recipe supports colour and filters only; use per-image geometry edits")
            if donor is not None or reference is not None:raise ValueError("Batch recipe does not accept reference inputs")
            def mask_at(m,i):
                if m is None:return None
                if m.ndim!=3 or m.shape[0] not in (1,n) or tuple(m.shape[1:])!=(h,w):
                    raise ValueError("Batch mask must match image and contain one or N frames")
                return m[0 if m.shape[0]==1 else i: (0 if m.shape[0]==1 else i)+1]
            rgba=torch.empty((n,h,w,4),dtype=torch.float32);sels=torch.empty((n,h,w),dtype=torch.float32)
            for i in range(n):
                rgb,a,combined,s,report=self.run(image[i:i+1],recipe,mask_at(selection,i),mask_at(foreground_opacity,i))
                rgba[i].copy_(combined[0]);sels[i].copy_(s[0])
            return rgba[...,:3],rgba[...,3],rgba,sels,json.dumps({"mode":"CPU colour batch","frames":n,"source_preserved":True})
        if image.ndim==4 and image.shape[-1]==4 and image.shape[0]==1:
            embedded=image[...,3]
            image=image[...,:3]
        else:
            embedded=None
        rgb=rgb_photo(image)
        opacity=foreground_opacity if foreground_opacity is not None else embedded
        a=np.ones(rgb.shape[:2],np.float32) if opacity is None else _opacity(opacity,rgb.shape[:2])
        s=None if selection is None else _opacity(selection,rgb.shape[:2])
        d=None if donor is None else _rgb(donor[...,:3])
        ref=None if reference is None else _opacity(reference,rgb.shape[:2])
        reports=[]
        rgb,a,s=apply_recipe(rgb,a,recipe,s,d,ref,reports)
        report={"mode":"CPU","size":[int(a.shape[1]),int(a.shape[0])],"source_preserved":True,"operations":reports}
        validate_photo(rgb,a)
        color=torch.from_numpy(np.ascontiguousarray(rgb))[None]
        alpha=torch.from_numpy(np.ascontiguousarray(a))[None]
        rgba=torch.cat((color,alpha[...,None]),dim=-1)
        receipt=json.dumps(report,allow_nan=False)
        return color,alpha,rgba,torch.from_numpy(s)[None],receipt

NODE_CLASS_MAPPINGS={"PoroshPhotoRecipe":PoroshPhotoRecipe}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshPhotoRecipe":"Photo Recipe (CPU)"}
