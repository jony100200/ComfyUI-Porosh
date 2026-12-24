import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.Encoders.gemma_h3_route import byte_spans,GemmaH3TextCLIP,NATIVE_TAPS,CONTRACT,WIDTH,TARGET_WIDTH,configure_native_taps
from porosh_test_root.ReferenceLibrary.reference_manifest import EncoderIdentity
from porosh_test_root.Encoders.encoder_alignment import AlignmentMap
from porosh_test_root.Encoders.token_span_plan import compile_span_plan
class GemmaRouteTests(unittest.TestCase):
 def test_utf8_offsets(self):
  self.assertEqual(byte_spans('aé猫',[(0,1),(1,2),(2,3)]),[(0,1),(1,3),(3,6)])
  for offsets in [[(0,1),(2,3)],[(0,2),(1,3)],[(0,2)],[(0,0),(0,3)]]:
   with self.assertRaises(ValueError):byte_spans('abc',offsets)
 def test_native_tap_geometry(self):
  self.assertEqual(NATIVE_TAPS,(0,15,22,29,32,34))
 def test_route_rejects_unqualified_modalities(self):
  c=object.__new__(GemmaH3TextCLIP)
  for kw in ({'images':[object()]},{'minimax_ref_items':[{'type':'audio'}]},{'return_word_ids':True}):
   with self.assertRaises(ValueError):c.tokenize('red mug',**kw)
  for p in ('','<|im_start|>','<Picture 1>: a mug'):
   with self.assertRaises(ValueError):c.tokenize(p)
 def test_native_route_shapes_and_tags(self):
  # Use a small target width for the fixture, retaining actual Gemma tap geometry.
  donor=EncoderIdentity('donor','a'*64,'b'*64);target=EncoderIdentity('h3-video','c'*64,'d'*64)
  matrix=torch.zeros(len(NATIVE_TAPS)*WIDTH,3);matrix[0]=1
  affine=AlignmentMap(donor,target,matrix,torch.zeros(3),CONTRACT,key_digest='e'*64)
  states=torch.zeros(1,len(NATIVE_TAPS),3,WIDTH);states[0,0,1,0]=2;states[0,0,2,0]=4
  c=object.__new__(GemmaH3TextCLIP);c.alignment=affine
  c.clip=SimpleNamespace(encode_from_tokens_scheduled=lambda t:[[states,{'pooled_output':None}]])
  tokens={'native':{},'donor_spans':[(0,2),(2,4)],'target_spans':[(0,1),(1,4)],'target_ids':[1,2]}
  result=c._encode(tokens)
  self.assertEqual(result[0][0].shape,(1,2,3))
  torch.testing.assert_close(result[0][0][0,:,0],torch.tensor([2.,10/3]))
  self.assertEqual(result[0][1]['minimax_token_tags'].tolist(),[1,1])
 def test_real_width_admission(self):
  # Check widened projection input contract without allocating a large key.
  donor=EncoderIdentity('donor','a'*64,'b'*64);target=EncoderIdentity('h3-video','c'*64,'d'*64)
  a=AlignmentMap(donor,target,torch.ones(9216,2),torch.zeros(2),CONTRACT)
  y=a.apply(torch.ones(1,1,9216),donor,target,CONTRACT)
  torch.testing.assert_close(y,torch.full((1,1,2),9216.))

 def test_owned_native_tap_defaults(self):
  model=SimpleNamespace(num_layers=35,layer_norm_hidden_state=False,options_default=("all",None,True))
  model.reset_clip_options=lambda:setattr(model,"layer",model.options_default[0])
  clip=SimpleNamespace(cond_stage_model=SimpleNamespace(gemma4=model))
  clip.clip_layer=lambda layers:setattr(clip,"layer_idx",layers)
  self.assertIs(configure_native_taps(clip),clip)
  self.assertEqual(tuple(model.layer),NATIVE_TAPS)
  model.layer="all"
  model.reset_clip_options()
  self.assertEqual(tuple(model.layer),NATIVE_TAPS)
  self.assertEqual(tuple(clip.layer_idx),NATIVE_TAPS)
