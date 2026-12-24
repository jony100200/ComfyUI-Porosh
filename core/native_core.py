"""Optional native CPU recipe backend. No load until explicitly requested.
Only call with recipe-owned, stable CPU arrays; no arbitrary GPU/graph pointers.
"""
import ctypes
import logging
import os
import sys
from functools import lru_cache
import numpy as np
from pathlib import Path

def make_mix(dll, fallback):
    if getattr(sys, '_is_gil_enabled', lambda: True)() is False:
        raise RuntimeError('Native recipe requires GIL-enabled Python')
    path = Path(dll)
    if not path.is_absolute() or not path.is_file():
        raise ValueError('Native core requires an existing absolute library path')
    lib=ctypes.PyDLL(str(path.resolve(strict=True)))
    version=lib.porosh_abi_version
    version.restype=ctypes.c_uint32
    if version()!=1: raise RuntimeError("Native ABI mismatch")
    fn=lib.porosh_blend_checked
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_size_t]
    fn.restype=ctypes.c_int32
    counters={"native":0,"fallback":0}
    def mix(a,b,m):
        valid=all(type(x) is np.ndarray and x.dtype==np.float32 and x.flags.c_contiguous and x.flags.aligned for x in (a,b,m))
        if valid and a.ndim==3 and a.shape[-1]==3 and b.shape==a.shape and m.shape==a.shape[:2] and 0<m.size<=8*1024*1024:
            out=np.zeros_like(a)
            if fn(a.ctypes.data,b.ctypes.data,m.ctypes.data,out.ctypes.data,m.size)==1:
                counters["native"]+=1
                return out
            del out
        if not counters["fallback"]:
            logging.getLogger(__name__).info("Porosh native blend: unsupported layout or values; using NumPy")
        counters["fallback"]+=1
        return fallback(a,b,m)
    return mix,counters


@lru_cache(maxsize=1)
def _configured(path, fallback):
    try:
        blend, _ = make_mix(path, fallback)
    except (OSError, AttributeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("Porosh native core unavailable; using NumPy: %s", exc)
        return fallback
    logging.getLogger(__name__).info("Porosh native CPU recipe enabled")
    return blend


def recipe_blend(fallback):
    """Only the process operator can opt in; no graph path or auto-download."""
    path = os.environ.get("POROSH_NATIVE_CORE")
    return _configured(path, fallback) if path else fallback
