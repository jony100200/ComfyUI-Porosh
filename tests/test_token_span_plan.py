import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.Encoders.token_span_plan import compile_span_plan,apply_span_plan
from porosh_test_root.Encoders.encoder_alignment import align_token_states
class SpanTests(unittest.TestCase):
 def test_identity_owns_output(self):
  x=torch.randn(2,5,7)
  spans=[(i,i+1) for i in range(5)]
  p=compile_span_plan(spans,spans)
  self.assertEqual(p.mode,'identity')
  y=apply_span_plan(x,p)
  self.assertTrue(torch.equal(x,y))
  self.assertNotEqual(x.data_ptr(),y.data_ptr())
 def test_split_gather(self):
  x=torch.randn(2,3,7,dtype=torch.bfloat16)
  p=compile_span_plan([(0,2),(2,4),(4,6)],[(0,1),(1,2),(4,6)])
  self.assertEqual(p.mode,'gather')
  self.assertTrue(torch.equal(apply_span_plan(x,p,tile_bytes=64),x[:,[0,0,2]].float()))
 def test_reduce_tiled(self):
  x=torch.randn(2,8,11)
  d=[(i,i+1) for i in range(8)]
  t=[(0,3),(3,5),(5,8)]
  p=compile_span_plan(d,t)
  expected=torch.stack([x[:,a:b].mean(1) for a,b in t],1)
  for tile in (1,128,4096):
   torch.testing.assert_close(apply_span_plan(x,p,tile_bytes=tile),expected)
 def test_gap_and_nonfinite(self):
  with self.assertRaises(ValueError):compile_span_plan([(0,1),(2,3)],[(0,3)])
  p=compile_span_plan([(0,1)],[(0,1)])
  with self.assertRaises(ValueError):apply_span_plan(torch.tensor([[float('nan')]]),p)
 def test_budget(self):
  p=compile_span_plan([(0,1),(1,2)],[(0,2)])
  with self.assertRaises(ValueError):apply_span_plan(torch.ones(2,8),p,work_bytes=32)
 def test_uneven_spans(self):
  x=torch.tensor([[2.,4.],[8.,10.],[14.,16.]])
  actual=align_token_states(x,[(0,3),(3,5),(5,9)],[(0,4),(4,9)])
  torch.testing.assert_close(actual,torch.tensor([[3.5,5.5],[12.8,14.8]]))
