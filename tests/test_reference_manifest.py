"""Standalone CPU regression tests: no ComfyUI import or model loading."""
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.ReferenceLibrary.reference_manifest import (EncoderIdentity, Reference, ReferenceSet, digest,
                                vae_key, conditioning_key)
from porosh_test_root.ReferenceLibrary.reference_tensor_cache import TensorCache, CacheUnavailable, _writer_lock

A = "a" * 64
B = "b" * 64
C = "c" * 64


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.face = Reference("resident", "face", "face.png", A)
        self.room = Reference("room1", "room", "room.png", B)
        self.enc = EncoderIdentity("h3", A, B)

    def test_roundtrip(self):
        refs = ReferenceSet((self.face, self.room))
        self.assertEqual(ReferenceSet.from_json(refs.to_json()), refs)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            ReferenceSet((self.face, self.face))

    def test_bad_path(self):
        for p in ("../face.png", "/face.png", "C:/face.png", "a\\b.png", "a//b.png"):
            with self.subTest(p=p), self.assertRaises(ValueError):
                Reference("resident", "face", p, A)

    def test_changed_source(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "face.png"
            p.write_bytes(b"before")
            ref = Reference.from_source(root, "resident", "face", "face.png")
            ref.verify(root)
            p.write_bytes(b"after")
            with self.assertRaises(ValueError):
                ref.verify(root)

    def test_vae_identity(self):
        k = vae_key(self.face, self.enc, {"size": 512})
        self.assertEqual(k, vae_key(Reference("other", "outfit", "copy.png", A),
                                    self.enc, {"size": 512}))
        self.assertNotEqual(k, vae_key(self.face, EncoderIdentity("h3", C, B), {"size": 512}))
        self.assertNotEqual(k, vae_key(self.face, self.enc, {"size": 768}))

    def test_order_prompt_and_encoder(self):
        refs = ReferenceSet((self.face, self.room))
        k = conditioning_key(refs, self.enc, "hello", {})
        self.assertNotEqual(k, conditioning_key(refs, self.enc, "goodbye", {}))
        self.assertNotEqual(k, conditioning_key(ReferenceSet((self.room, self.face)), self.enc, "hello", {}))
        self.assertNotEqual(k, conditioning_key(refs, EncoderIdentity("h3", A, C), "hello", {}))

    def test_manifest_budget(self):
        with self.assertRaises(ValueError):
            ReferenceSet.from_json(b" " * 131073)
        with self.assertRaises(ValueError):
            ReferenceSet.from_json(b'{"schema":true,"entries":[]}')

    def test_invalid_metadata(self):
        with self.assertRaises(ValueError):
            digest({"x": float("nan")})


class CacheTests(unittest.TestCase):
    def test_exact_roundtrip_and_immutability(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root)
            self.assertIsNone(cache.get(A))
            for i, dtype in enumerate((torch.float16, torch.bfloat16, torch.float32)):
                key = digest(i)
                t = torch.arange(16, dtype=dtype).reshape(4, 4)
                self.assertTrue(cache.put(key, t))
                self.assertFalse(cache.put(key, t + 1))
                got = cache.get(key)
                self.assertEqual(got.dtype, dtype)
                self.assertTrue(torch.equal(t, got))
                del got

    def test_budget_and_invalid_tensor(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            c = TensorCache(root, 16)
            for t in (torch.zeros(5), torch.tensor([float("nan")]),
                      torch.zeros(2,2).T, torch.tensor([1])):
                with self.subTest(t=t), self.assertRaises(ValueError):
                    c.put(A, t)
            self.assertIsNone(c.get(A))

    def test_corrupt_and_wrong_key(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            c = TensorCache(root)
            c.put(A, torch.ones(2))
            (Path(root) / (A + ".safetensors")).rename(Path(root) / (B + ".safetensors"))
            with self.assertRaises(ValueError):
                c.get(B)
            (Path(root) / (C + ".safetensors")).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                c.get(C)

    def test_reuse_and_storage(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root)
            calls = []
            def encode():
                calls.append(1)
                return torch.ones((1, 24, 1, 64, 64), dtype=torch.float16)
            first, hit = cache.get_or_encode(A, encode)
            self.assertFalse(hit)
            second, hit = cache.get_or_encode(A, encode)
            self.assertTrue(hit)
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.equal(first, second))
            cache.put(B, first.float())
            half_bytes = (Path(root) / (A + ".safetensors")).stat().st_size
            full_bytes = (Path(root) / (B + ".safetensors")).stat().st_size
            self.assertLess(half_bytes, full_bytes)
            print(f"storage fixture: FP16={half_bytes} bytes; FP32={full_bytes} bytes")
            del first, second

    def test_writer_contention(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root)
            other = TensorCache(root)
            value = torch.ones(4)
            with ThreadPoolExecutor(max_workers=1) as pool:
                with _writer_lock(cache.root):
                    # Competing writer must fail promptly, never deadlock.
                    with self.assertRaises(CacheUnavailable):
                        pool.submit(other.put, A, value).result(timeout=5)
                    got, hit = pool.submit(other.get_or_encode, B, lambda: value).result(timeout=5)
                    self.assertFalse(hit)
                    self.assertTrue(torch.equal(got, value))
                self.assertTrue(pool.submit(other.put, A, value).result(timeout=5))
            self.assertTrue(torch.equal(cache.get(A), value))
            self.assertIsNone(cache.get(B))
            self.assertEqual(list(Path(root).glob("*.tmp")), [])

    def test_readers_do_not_overwrite_published_value(self):
        import torch
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root)
            value = torch.arange(8, dtype=torch.float32)
            cache.put(A, value)
            def read():
                got = TensorCache(root).get(A)
                self.assertTrue(torch.equal(got, value))
                got.add_(10)
            with ThreadPoolExecutor(max_workers=2) as pool:
                for job in (pool.submit(read), pool.submit(read)):
                    job.result(timeout=5)
            self.assertTrue(torch.equal(cache.get(A), value))


if __name__ == "__main__":
    unittest.main()
