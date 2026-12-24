"""Expose the installed one-step backend's native tile controls without copying its pipeline."""
import inspect
import json
import math
import time

from .super_resolution import validate_image

TILE_SIZES = (512, 768, 1024, 1280)


def tile_geometry(height, width, tile_size, overlap, batch_size):
    if (type(height) is not int or type(width) is not int or min(height,width)<1
            or height*width>4_194_304 or tile_size not in TILE_SIZES
            or not math.isfinite(overlap) or not .125<=overlap<=.5
            or type(batch_size) is not int or batch_size not in (1,2)
            or (batch_size==2 and tile_size>1024)):
        raise ValueError("Invalid or unsupported tile geometry")
    side = tile_size//2
    stride = max(1,int(side*(1-overlap)))
    def count(n):
        return 1+math.ceil(max(0,n-side)/stride)
    rows,cols = count(height),count(width)
    if rows*cols>256:
        raise ValueError("Tile count exceeds the still-image limit")
    return {"rows":rows,"cols":cols,"tiles":rows*cols,
            "processed_output_pixels":rows*cols*tile_size**2,
            "output_pixels":height*width*4,
            "tile_batch_size":batch_size}


class KSSuperResolutionTiles:
    CATEGORY = "Porosh/02 Enhance"
    DESCRIPTION = "Experimental native tile controls for a compatible loaded one-step ImageSR backend. No extra model load."
    RETURN_TYPES = ("IMAGE","STRING")
    RETURN_NAMES = ("image","report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "imagesr_model":("KANDINSKY_IMAGESR_MODEL",),
            "image":("IMAGE",),
            "tile_size":([str(t) for t in TILE_SIZES],{"default":"1024"}),
            "overlap":("FLOAT",{"default":.25,"min":.125,"max":.5,"step":.025}),
            "tile_batch_size":("INT",{"default":1,"min":1,"max":2}),
            "creativity":("INT",{"default":1,"min":0,"max":8}),
        }}

    def run(self,imagesr_model,image,tile_size,overlap,tile_batch_size,creativity):
        h,w = validate_image(image)
        tile_size = int(tile_size)
        geometry = tile_geometry(h,w,tile_size,overlap,tile_batch_size)
        if type(creativity) is not int or not 0<=creativity<=8:
            raise ValueError("Invalid creativity")
        pipe = getattr(imagesr_model,"pipeline",None)
        patcher = getattr(imagesr_model,"patcher",None)
        if pipe is None or patcher is None:
            raise ValueError("Connect a compatible native ImageSR model handle")
        params = inspect.signature(pipe.__call__).parameters
        if not {"tile_size","overlap","tile_batch_size","upscale_factor","output_type","creativity"} <= set(params):
            raise ValueError("Installed backend does not expose compatible tile controls")
        if 2 not in pipe.upscale_factors:
            raise ValueError("Backend does not support 2x")
        config = pipe.transformer.config
        baked_side = getattr(config,"baked_latent_size",None)
        if baked_side is not None and tile_size!=int(baked_side)*8:
            raise ValueError("Baked model requires its trained tile size")
        if tile_batch_size!=1 and getattr(config,"baked_visual_modulation",False):
            raise ValueError("Baked model requires tile batch size one")
        from comfy import model_management as mm
        import torch
        # Conservative reservation based on the installed backend's baseline.
        # This is not a measured peak or an OOM guarantee.
        activation = math.ceil((4<<30)*(tile_size/1024)**2*tile_batch_size)
        padded_pixels = max(h*2,tile_size)*max(w*2,tile_size)
        mm.throw_exception_if_processing_interrupted()
        mm.load_models_gpu([patcher],memory_required=activation+32*padded_pixels,force_full_load=True)
        start = time.perf_counter()
        with torch.inference_mode(False),torch.no_grad():
            result = pipe(image[0].movedim(-1,0),upscale_factor=2,
                          creativity=creativity,tile_size=tile_size,overlap=overlap,
                          tile_batch_size=tile_batch_size,output_type="pt")
        output = result.images.movedim(1,-1)
        if validate_image(output,4_194_304*4)!=(h*2,w*2):
            raise ValueError("Backend returned incorrect dimensions")
        report = json.dumps({**geometry,"tile_size":tile_size,"overlap":overlap,
                             "pipeline_seconds":time.perf_counter()-start,
                             "note":"Experimental settings; inspect seams and detail."})
        return output.to(mm.intermediate_device()),report


NODE_CLASS_MAPPINGS = {"KSSuperResolutionTiles":KSSuperResolutionTiles}
NODE_DISPLAY_NAME_MAPPINGS = {"KSSuperResolutionTiles":"KS Super Resolution Tiles (Experimental)"}
