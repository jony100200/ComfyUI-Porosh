import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.ReferenceLibrary.reference_tensor_cache import TensorCache,CacheUnavailable
class CachePortabilityTests(unittest.TestCase):
 def test_unsupported_hardlink_preserves_immutable_publication(self):
  with tempfile.TemporaryDirectory() as d:
   cache=TensorCache(d);key='a'*64;x=torch.ones(2,4)
   with patch('porosh_test_root.ReferenceLibrary.reference_tensor_cache.os.link',side_effect=OSError('no links')):
    if os.name=='nt':
     self.assertTrue(cache.put(key,x))
     self.assertFalse(cache.put(key,torch.zeros_like(x)))
     self.assertTrue(torch.equal(cache.get(key),x))
    else:
     with self.assertRaises(CacheUnavailable):cache.put(key,x)
   self.assertEqual(list(Path(d).glob('*.tmp')),[])
 def test_publication_unavailable_does_not_fail_encoding(self):
  with tempfile.TemporaryDirectory() as d:
   cache=TensorCache(d);x=torch.ones(2,4)
   with patch('porosh_test_root.ReferenceLibrary.reference_tensor_cache.os.link',side_effect=OSError('no links')),patch('porosh_test_root.ReferenceLibrary.reference_tensor_cache.os.rename',side_effect=OSError('no rename')):
    got,hit=cache.get_or_encode('b'*64,lambda:x)
    self.assertFalse(hit);self.assertTrue(torch.equal(got,x))
