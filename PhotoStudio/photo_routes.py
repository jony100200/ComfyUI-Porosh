"""Bounded same-origin CPU endpoint for the Photo Studio browser workspace."""
import asyncio
import base64
import binascii
import io
import json
from threading import Lock

import numpy as np
from PIL import Image
from aiohttp import web
from server import PromptServer
from ..AlphaStudio.alpha_core import MAX_PIXELS
from .photo_edit import apply_recipe

from .photo_io import decode_png, encode_png, MAX_BODY
_busy=Lock()

def process(data):
    if not isinstance(data,dict) or set(data)-{"image","selection","recipe","donor","reference","bits"}:
        raise ValueError("Invalid edit request")
    rgba=decode_png(data.get("image"),"RGBA")
    mask=decode_png(data["selection"],"L") if data.get("selection") else None
    donor=decode_png(data["donor"],"RGB") if data.get("donor") else None
    ref=decode_png(data["reference"],"L") if data.get("reference") else None
    bits=data.get("bits",8)
    if type(bits) is not int or bits not in (8,16):raise ValueError("Invalid PNG precision")
    reports=[]
    rgb,a,s=apply_recipe(rgba[...,:3],rgba[...,3],data.get("recipe"),mask,donor,ref,reports)
    return {"image":encode_png(np.dstack((rgb,a)),"RGBA",bits),"selection":encode_png(s,"L",bits),
            "width":a.shape[1],"height":a.shape[0],"reports":reports}


def decode_layers(data):
    from .photo_layers import compose,MAX_LAYERS,MAX_TOTAL_PIXELS
    if not isinstance(data,dict) or set(data)-{"layers","width","height","bits"} or not {"layers","width","height"}<=set(data):
        raise ValueError("Expected layer document")
    bits=data.get("bits",8)
    if type(bits) is not int or bits not in (8,16):raise ValueError("Invalid composite PNG precision")
    layers=data["layers"]
    if not isinstance(layers,list) or not 1<=len(layers)<=MAX_LAYERS:
        raise ValueError("Use one to eight raster layers")
    decoded=[];total=0
    for item in layers:
        if not isinstance(item,dict) or "image" not in item:
            raise ValueError("Invalid layer")
        rgba=decode_png(item["image"],"RGBA",MAX_PIXELS)
        total+=rgba.shape[0]*rgba.shape[1]
        if total>MAX_TOTAL_PIXELS:raise ValueError("Layer source pixel budget exceeded")
        layer={k:v for k,v in item.items() if k not in ("image","layer_mask","adjustment_mask","layer_mask_array","adjustment_mask_array")}
        for key in ("layer_mask","adjustment_mask"):
            if item.get(key) is not None:
                m=decode_png(item[key],"L",MAX_PIXELS)
                if m.shape!=rgba.shape[:2]:raise ValueError("Layer mask must match untransformed source")
                layer[key+"_array"]=m
        decoded.append({**layer,"rgba":rgba})
    return decoded,bits

def process_layers(data):
    from .photo_layers import compose
    decoded,bits=decode_layers(data)
    result=compose(decoded,data["width"],data["height"])
    return {"image":encode_png(result,"RGBA",bits),"width":result.shape[1],"height":result.shape[0]}

async def handle(request,processor):
    # One edit at a time; no queued work, model load or server-side files.
    if not _busy.acquire(blocking=False):
        return web.json_response({"error":"Photo Studio is busy"},status=429)
    try:
        if request.content_length is not None and request.content_length>MAX_BODY:
            raise ValueError("Request exceeds photo budget")
        body=bytearray()
        async for chunk in request.content.iter_chunked(65536):
            if len(body)+len(chunk)>MAX_BODY:
                raise ValueError("Request exceeds photo budget")
            body.extend(chunk)
        data=json.loads(body)
        # Keep the lock until the worker actually exits, even if the client disconnects.
        task=asyncio.create_task(asyncio.to_thread(processor,data))
        try:
            result=await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        return web.json_response(result)
    except (ValueError,TypeError,KeyError,OSError,binascii.Error,Image.DecompressionBombError) as exc:
        return web.json_response({"error":str(exc)[:300]},status=400)
    finally:
        _busy.release()

@PromptServer.instance.routes.post("/porosh/photo/apply")
async def apply_photo(request):
    return await handle(request,process)

@PromptServer.instance.routes.post("/porosh/photo/compose")
async def compose_photo(request):
    return await handle(request,process_layers)


def store_transfer(data):
    from .photo_transfer import write_transfer
    from .photo_edit import mask_value
    import folder_paths
    if not isinstance(data,dict) or set(data)!={"image","selection"}:
        raise ValueError("Expected photo and selection")
    rgba=decode_png(data["image"],"RGBA")
    selection=decode_png(data["selection"],"L")
    mask_value(selection,rgba.shape[:2])
    token=write_transfer(folder_paths.get_input_directory(),rgba,selection)
    return {"token":token}

@PromptServer.instance.routes.post("/porosh/photo/return")
async def return_photo(request):
    return await handle(request,store_transfer)


def export_openraster(data):
    from .photo_openraster import export_ora
    layers,_=decode_layers(data)
    return {'ora':export_ora(layers,data['width'],data['height'])}

def import_openraster(data):
    from .photo_openraster import import_ora
    if not isinstance(data,dict) or set(data)!={'ora'}:raise ValueError('Expected ORA payload')
    return import_ora(data['ora'])

@PromptServer.instance.routes.post('/porosh/photo/ora/export')
async def ora_export(request):
    return await handle(request,export_openraster)

@PromptServer.instance.routes.post('/porosh/photo/ora/import')
async def ora_import(request):
    return await handle(request,import_openraster)
