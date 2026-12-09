import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from encoder_identity import _runtime_state
class StockAdmissionTests(unittest.TestCase):
    def test_stock_cast_patch(self):
        model=SimpleNamespace(patcher=SimpleNamespace(object_patches={"manual_cast_dtype":torch.float32}))
        self.assertTrue(_runtime_state(model))
        model.patcher.object_patches["manual_cast_dtype"]=torch.float16
        with self.assertRaises(ValueError): _runtime_state(model)
    def test_untrusted_patch_rejected(self):
        model=SimpleNamespace(patcher=SimpleNamespace(object_patches={"manual_cast_dtype":torch.float32,"forward":object()}))
        with self.assertRaises(ValueError): _runtime_state(model)
    def test_weight_wrappers_rejected(self):
        model=SimpleNamespace(patcher=SimpleNamespace(object_patches={"manual_cast_dtype":torch.float32},weight_wrapper_patches={"weight":[lambda x:x]}))
        with self.assertRaises(ValueError): _runtime_state(model)
    def test_stock_cast_state_changes(self):
        model=SimpleNamespace(patcher=SimpleNamespace(object_patches={"manual_cast_dtype":torch.float32}))
        a=_runtime_state(model)
        model.patcher.object_patches.clear()
        self.assertNotEqual(a,_runtime_state(model))
