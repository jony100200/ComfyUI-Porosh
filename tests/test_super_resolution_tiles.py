"""Tile geometry and provider contract checks."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

pkg=types.ModuleType("porosh_tile_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
sr=importlib.import_module(pkg.__name__+".SuperResolution.super_resolution_tiles")


class TestTiles(unittest.TestCase):
    def test_native_geometry(self):
        self.assertEqual(sr.tile_geometry(1024,1024,1024,.25,1)["tiles"],9)
        self.assertEqual(sr.tile_geometry(1024,1024,1280,.25,1)["tiles"],4)
        self.assertEqual(sr.tile_geometry(384,384,768,.25,1)["tiles"],1)
        self.assertEqual(sr.tile_geometry(384,384,1024,.25,1)["tiles"],1)

    def test_reject_unbounded_settings(self):
        for args in ((1024,1024,1280,.25,2),(1024,1024,1024,0,1),
                     (99999,1,512,.25,1),(0,20,512,.25,1)):
            with self.subTest(args=args),self.assertRaises(ValueError):
                sr.tile_geometry(*args)

    def test_compatible_provider_receives_controls(self):
        class Pipe:
            upscale_factors=(2,)
            transformer=types.SimpleNamespace(config=types.SimpleNamespace())
            def __call__(self,image,*,upscale_factor,creativity,tile_size,overlap,tile_batch_size,output_type):
                self.args=(upscale_factor,creativity,tile_size,overlap,tile_batch_size,output_type)
                return types.SimpleNamespace(images=torch.zeros(1,3,image.shape[1]*2,image.shape[2]*2))
        pipe=Pipe()
        handle=types.SimpleNamespace(pipeline=pipe,patcher=object())
        mm=types.SimpleNamespace(throw_exception_if_processing_interrupted=lambda:None,
            load_models_gpu=lambda models,**kw:None,intermediate_device=lambda:"cpu")
        with patch.dict(sys.modules,{"comfy":types.SimpleNamespace(model_management=mm)}):
            out,report=sr.KSSuperResolutionTiles().run(handle,torch.zeros(1,32,48,3),"768",.25,1,1)
        self.assertEqual(out.shape,(1,64,96,3))
        self.assertEqual(pipe.args,(2,1,768,.25,1,"pt"))
        self.assertIn('"tiles": 1',report)

    def test_missing_handle(self):
        with self.assertRaises(ValueError):
            sr.KSSuperResolutionTiles().run(object(),torch.zeros(1,32,32,3),"1024",.25,1,1)


if __name__=="__main__":
    unittest.main()
