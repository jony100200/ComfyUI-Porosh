"""CPU contract tests for native H3 delegation and bounded cache storage."""
import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.Encoders.encoder_identity import fingerprint_encoder
from porosh_test_root.ReferenceLibrary.reference_manifest import EncoderIdentity
from porosh_test_root.ReferenceLibrary.reference_tensor_cache import TensorCache, CacheUnavailable
from porosh_test_root.Encoders.h3_reference_adapter import CachedH3StillVAE, h3_image_conditioning, h3_video_conditioning, pixel_key

A = "a" * 64
B = "b" * 64
C = "c" * 64


class MockVAE:
    output_device = "cpu"

    def __init__(self):
        self.calls = 0

    def encode(self, pixels):
        self.calls += 1
        return pixels.mean().expand(1, 24, 1, pixels.shape[1] // 16,
                                    pixels.shape[2] // 16).clone()


class IdentityTests(unittest.TestCase):
    def test_component_change_and_configuration(self):
        with tempfile.TemporaryDirectory() as root:
            weights = Path(root) / "weights.bin"
            projection = Path(root) / "projection.bin"
            weights.write_bytes(b"weights")
            projection.write_bytes(b"projection")
            files = {"weights": weights, "projector": projection}
            a = fingerprint_encoder("h3-image", files, {"precision": "fp16"})
            b = fingerprint_encoder("h3-image", dict(reversed(list(files.items()))),
                                    {"precision": "fp16"})
            self.assertEqual(a, b)
            self.assertNotEqual(a, fingerprint_encoder("h3-image", files, {"precision": "fp32"}))
            projection.write_bytes(b"new projection")
            self.assertNotEqual(a, fingerprint_encoder("h3-image", files, {"precision": "fp16"}))

    def test_weights_required(self):
        with self.assertRaises(ValueError):
            fingerprint_encoder("h3-image", {"projector": "missing"}, {})


class CapacityTests(unittest.TestCase):
    def test_capacity_bypass_preserves_result(self):
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root, max_entry_bytes=256, max_total_bytes=400)
            t = torch.ones(64, dtype=torch.float32)
            # Each file contains the 256-byte tensor plus a metadata header.
            with self.assertRaises(CacheUnavailable):
                cache.put(A, t)
            got, hit = cache.get_or_encode(A, lambda: t)
            self.assertIs(got, t)
            self.assertFalse(hit)
            self.assertIsNone(cache.get(A))
            self.assertEqual(list(Path(root).glob("*.tmp")), [])

    def test_committed_files_count_toward_limit(self):
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root, max_entry_bytes=256, max_total_bytes=600)
            t = torch.ones(64, dtype=torch.float32)
            self.assertTrue(cache.put(A, t))
            with self.assertRaises(CacheUnavailable):
                cache.put(B, t)
            self.assertTrue(torch.equal(cache.get(A), t))
            self.assertIsNone(cache.get(B))


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.enc = EncoderIdentity("h3-image", A, B)
        self.pixels = torch.rand(1, 64, 96, 3)

    def test_strided_pixels_match_contiguous(self):
        p = self.pixels.transpose(1, 2)
        self.assertFalse(p.is_contiguous())
        self.assertEqual(pixel_key(p, self.enc), pixel_key(p.contiguous(), self.enc))
        self.assertNotEqual(pixel_key(p, self.enc), pixel_key(p.half(), self.enc))

    def test_native_delegation_and_prompt_independent_vae(self):
        with tempfile.TemporaryDirectory() as root:
            cache = TensorCache(root)
            vae = MockVAE()
            seen = []
            def native(**kw):
                seen.append((kw["clip"], kw["prompt"], kw["width"], kw["height"]))
                return kw["vae"].encode(kw["images"]["image_1"])
            args = (object(), vae, self.enc, cache)
            first, s1 = h3_image_conditioning(*args, "one", 96, 64,
                {"image_1": self.pixels}, native_execute=native)
            second, s2 = h3_image_conditioning(*args, "two", 96, 64,
                {"image_1": self.pixels}, native_execute=native)
            self.assertEqual(vae.calls, 1)
            self.assertEqual(s1["misses"], 1)
            self.assertEqual(s2["hits"], 1)
            self.assertEqual(seen[1][1], "two")
            self.assertTrue(torch.equal(first, second))
            third, s3 = h3_image_conditioning(args[0], vae,
                EncoderIdentity("h3-image", C, B), cache, "two", 96, 64,
                {"image_1": self.pixels}, native_execute=native)
            self.assertEqual(s3["misses"], 1)
            self.assertEqual(vae.calls, 2)
            self.assertTrue(torch.equal(first, third))

    def test_unsupported_native_path_bypassed(self):
        with tempfile.TemporaryDirectory() as root:
            vae = MockVAE()
            proxy = CachedH3StillVAE(vae, self.enc, TensorCache(root))
            proxy.encode(torch.zeros(1, 48, 48, 3))
            self.assertEqual(proxy.bypasses, 1)
            self.assertEqual(vae.calls, 1)

    def test_video_native_passthrough(self):
        with tempfile.TemporaryDirectory() as root:
            vae = MockVAE()
            cache = TensorCache(root)
            audio = object()
            guide = torch.rand(5, 64, 96, 3)
            def native(**kw):
                self.assertIs(kw["audio_vae"], audio)
                self.assertIs(kw["ref_videos"]["ref_video_0"], guide)
                self.assertEqual(kw["length"], 124)
                return (kw["vae"].encode(kw["ref_images"]["ref_image_0"]),
                        kw["vae"].encode(guide))
            for i in range(2):
                _, stats = h3_video_conditioning(object(), vae,
                    EncoderIdentity("h3-video", A, B), cache, "scene", 96, 64, 124,
                    audio_vae=audio, ref_images={"ref_image_0": self.pixels},
                    ref_videos={"ref_video_0": guide}, native_execute=native)
                self.assertEqual(stats["bypasses"], 1)
                self.assertEqual(stats["hits"], i)
            self.assertEqual(vae.calls, 3)

    def test_bad_latent_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            vae = MockVAE()
            vae.encode = lambda pixels: torch.zeros(1, 16, 1, 4, 6)
            proxy = CachedH3StillVAE(vae, self.enc, TensorCache(root))
            with self.assertRaises(ValueError):
                proxy.encode(self.pixels)


if __name__ == "__main__":
    unittest.main()
