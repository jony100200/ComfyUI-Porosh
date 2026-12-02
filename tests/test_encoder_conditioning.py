"""Encoder admission, conditioning cache and affine alignment tests."""
import sys
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from encoder_identity import admit_encoder
from reference_manifest import EncoderIdentity
from reference_tensor_cache import TensorCache
from conditioning_cache import CachedCLIP
from encoder_alignment import fit_alignment, import_alignment_key
from reference_manifest import file_digest

A, B, C = "a"*64, "b"*64, "c"*64


class MockCLIP:
    def __init__(self):
        self.patcher = SimpleNamespace(patches={}, patches_uuid="original")
        self.calls = 0

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        self.calls += 1
        return [[torch.arange(24, dtype=torch.float16).view(1, 3, 8),
                 {"pooled_output": None, "minimax_token_tags": torch.tensor([0, 1, 2]),
                  "aux": ("tag", [True, 1.5])}]]


class AdmissionTests(unittest.TestCase):
    def test_identity_binding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"weights"
            path.write_bytes(b"weights")
            clip, binding = admit_encoder("h3-clip", {"weights": path}, {"precision":"fp16"},
                                          lambda paths: MockCLIP())
            self.assertEqual(binding.require(clip), binding.identity)
            with self.assertRaises(ValueError):
                binding.require(MockCLIP())
            clip.patcher.patches_uuid = "changed"
            with self.assertRaises(ValueError):
                binding.require(clip)

    def test_modified_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"weights"
            path.write_bytes(b"weights")
            clip, binding = admit_encoder("h3-clip", {"weights": path}, {},
                                          lambda paths: MockCLIP())
            path.write_bytes(b"changed weights")
            with self.assertRaises(ValueError):
                binding.require(clip)

    def test_mutation_during_loading(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"weights"
            path.write_bytes(b"weights")
            def loader(paths):
                paths["weights"].write_bytes(b"different weights")
                return MockCLIP()
            with self.assertRaises(ValueError):
                admit_encoder("h3-clip", {"weights": path}, {}, loader)


class ConditioningTests(unittest.TestCase):
    def test_persistent_exact_native_tree(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"weights"
            path.write_bytes(b"weights")
            clip, binding = admit_encoder("h3-clip", {"weights": path}, {},
                                          lambda paths: MockCLIP())
            cache = TensorCache(Path(d)/"cache")
            tokens = {"qwen": [(123, 1.0), (456, 1.0)],
                      "vision": torch.ones(1, 4, 4, 3)}
            a = CachedCLIP(clip, binding, cache, device=lambda:"cpu")
            first = a.encode_from_tokens_scheduled(tokens)
            b = CachedCLIP(clip, binding, TensorCache(Path(d)/"cache"), device=lambda:"cpu")
            second = b.encode_from_tokens_scheduled(tokens)
            self.assertEqual(clip.calls, 1)
            self.assertEqual(b.hits, 1)
            self.assertTrue(torch.equal(first[0][0], second[0][0]))
            self.assertEqual(second[0][0].dtype, torch.float16)
            self.assertTrue(torch.equal(first[0][1]["minimax_token_tags"],
                                        second[0][1]["minimax_token_tags"]))
            self.assertIsNone(second[0][1]["pooled_output"])
            self.assertEqual(second[0][1]["aux"], ("tag", [True, 1.5]))
            changed = {**tokens, "vision": torch.zeros(1, 4, 4, 3)}
            b.encode_from_tokens_scheduled(changed)
            self.assertEqual(clip.calls, 2)
            b.encode_from_tokens_scheduled(tokens, show_pbar=False)
            self.assertEqual(clip.calls, 3)
            b.encode_from_tokens_scheduled({"unsupported":object()})
            self.assertEqual(b.bypasses, 2)
            self.assertEqual(clip.calls, 4)

    def test_capacity_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"weights"; p.write_bytes(b"weights")
            clip, binding = admit_encoder("h3-clip", {"weights":p}, {}, lambda _:MockCLIP())
            proxy = CachedCLIP(clip, binding, TensorCache(Path(d)/"cache",128,128),
                               device=lambda:"cpu")
            for _ in range(2):
                self.assertEqual(proxy.encode_from_tokens_scheduled({"text":"a"})[0][0].shape,
                                 (1,3,8))
            self.assertEqual(clip.calls, 2)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.donor = EncoderIdentity("donor", A, B)
        self.target = EncoderIdentity("target", B, C)
        g = torch.Generator().manual_seed(123)
        self.x = torch.randn(128, 4, generator=g)
        q, _ = torch.linalg.qr(torch.randn(4,4,generator=g))
        self.w = q * 2.5
        self.bias = torch.tensor([1.,2.,3.,4.])
        self.y = self.x @ self.w + self.bias
        self.test = torch.randn(32,4,generator=g)

    def test_procrustes_heldout(self):
        m = fit_alignment(self.x, self.y, self.donor, self.target, "paired-v1")
        z = m.apply(self.test, self.donor, self.target, "paired-v1")
        self.assertTrue(torch.allclose(z, self.test @ self.w + self.bias, atol=1e-5))
        with self.assertRaises(ValueError):
            m.apply(self.test, self.target, self.donor, "paired-v1")
        with self.assertRaises(ValueError):
            m.apply(self.test, self.donor, self.target, "wrong-tokenizer")

    def test_rectangular_ridge(self):
        m = fit_alignment(self.x, self.y[:,:3], self.donor, self.target, "paired-v1",
                          method="ridge", ridge=1e-6)
        z = m.apply(self.test, self.donor, self.target, "paired-v1")
        self.assertTrue(torch.allclose(z, (self.test @ self.w+self.bias)[:,:3], atol=1e-5))

    def test_import_key(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"key.safetensors"
            meta = {"format":"platos_key_v1", "donor":"fixture", "target":"fixture2"}
            save_file({"R":self.w.contiguous(), "scale":torch.ones(1), "donor_mean":torch.zeros(4),
                       "target_mean":self.bias}, str(path), metadata=meta)
            sha = file_digest(path, 1024*1024)
            m = import_alignment_key(path, sha, self.donor, self.target, "paired-v1", meta)
            self.assertTrue(torch.allclose(m.apply(self.test, self.donor, self.target,
                                                  "paired-v1"), self.test @ self.w + self.bias))
            with self.assertRaises(ValueError):
                import_alignment_key(path, "0"*64, self.donor, self.target, "paired-v1", meta)
            with self.assertRaises(ValueError):
                import_alignment_key(path, sha, self.donor, self.target, "paired-v1",
                                 {"donor":"unverified"})

    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):
            fit_alignment(self.x, self.y[:-1], self.donor, self.target, "paired-v1")
        with self.assertRaises(ValueError):
            fit_alignment(self.x, self.y, self.donor, self.target, "paired-v1",
                          method="ridge", ridge=0.)
        with self.assertRaises(ValueError):
            fit_alignment(self.x * float("nan"), self.y, self.donor, self.target, "paired-v1")


if __name__ == "__main__":
    unittest.main()
