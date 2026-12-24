"""Encoder admission, conditioning cache and affine alignment tests."""
import sys
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.Encoders.encoder_identity import admit_encoder
from porosh_test_root.ReferenceLibrary.reference_manifest import EncoderIdentity
from porosh_test_root.ReferenceLibrary.reference_tensor_cache import TensorCache
from porosh_test_root.Encoders.conditioning_cache import AlignedCLIP, CachedCLIP
from porosh_test_root.Encoders.encoder_nodes import read_route
from porosh_test_root.Encoders.encoder_routes import H3TextAlignedCLIP, Krea2AlignedCLIP
from porosh_test_root.Encoders.encoder_alignment import align_token_states, fit_alignment, fit_alignment_batches, import_alignment_key
from porosh_test_root.ReferenceLibrary.reference_manifest import file_digest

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

    def test_layer_or_tokenizer_change_revokes_binding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights"
            path.write_bytes(b"weights")
            for attribute, value in (("layer_idx", [1, 4]), ("tokenizer_options", {"template": "changed"})):
                clip, binding = admit_encoder("h3-clip", {"weights": path}, {}, lambda _: MockCLIP())
                setattr(clip, attribute, value)
                with self.assertRaisesRegex(ValueError, "runtime state changed"):
                    binding.require(clip)


class ConditioningTests(unittest.TestCase):
    def test_projected_multimodal_cache_isolated_from_native_and_other_keys(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights"
            path.write_bytes(b"weights")
            clip, binding = admit_encoder("h3-clip", {"weights": path}, {}, lambda _: MockCLIP())
            cache = TensorCache(Path(d) / "cache")
            tokens = {"text": "test", "vision": torch.ones(1, 4, 4, 3)}
            native = CachedCLIP(clip, binding, cache, device=lambda: "cpu")
            native.encode_from_tokens_scheduled(tokens)
            target = EncoderIdentity("h3-target", B, C)
            meta = {"format": "platos_key_v1", "donor": "test-fixture"}
            def key(multiplier):
                file = Path(d) / f"key-{multiplier}.safetensors"
                save_file({"R": torch.ones(8, 2) * multiplier, "scale": torch.ones(1),
                           "donor_mean": torch.zeros(8), "target_mean": torch.ones(2)}, str(file), metadata=meta)
                return import_alignment_key(file, file_digest(file), binding.identity, target, "paired-v1", meta)

            def bound(route, passthrough=("minimax_token_tags", "aux")):
                return AlignedCLIP(clip, binding, cache, route, passthrough=passthrough, device=lambda: "cpu")

            one = key(1)
            projected = bound(one)
            states, metadata = projected.encode_from_tokens_scheduled(tokens)[0]
            self.assertEqual(states.shape, (1, 3, 2))
            self.assertEqual(metadata["minimax_token_tags"].tolist(), [0, 1, 2])
            hit = bound(one)
            torch.testing.assert_close(hit.encode_from_tokens_scheduled(tokens)[0][0], states)
            self.assertEqual(hit.hits, 1)
            other = bound(key(2)).encode_from_tokens_scheduled(tokens)[0][0]
            torch.testing.assert_close(other, states * 2 - 1)
            self.assertEqual(clip.calls, 3)
            with self.assertRaisesRegex(ValueError, "Unverified target metadata"):
                bound(one, ("minimax_token_tags",)).encode_from_tokens_scheduled(tokens)
            projected.encode_from_tokens_scheduled({**tokens, "vision": torch.zeros(1, 4, 4, 3)})
            self.assertEqual(clip.calls, 5)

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

    def test_streaming_matches_full_fit_at_uneven_boundaries(self):
        for method in ("ridge", "procrustes"):
            for width in (3, 4):
                y = self.y[:, :width]
                kw = {"method": method}
                expected = fit_alignment(self.x, y, self.donor, self.target, "paired-v1", **kw)
                boundaries = (0, 1, 24, 38, 127, 128)
                chunks = ((self.x[a:b], y[a:b]) for a, b in zip(boundaries, boundaries[1:]))
                actual = fit_alignment_batches(chunks, self.donor, self.target, "paired-v1", **kw)
                torch.testing.assert_close(actual.weight, expected.weight)
                torch.testing.assert_close(actual.bias, expected.bias)

    def test_platokeys_multilayer_and_flatten_order(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "stack.safetensors"
            w = torch.arange(24, dtype=torch.float32).view(2, 3, 4) / 32
            mx = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
            my = torch.tensor([[3., 5., 7.], [2., 4., 6.]])
            meta = {"plato.format_version": "1", "plato.flatten_layers": "true",
                    "plato.source_model": "fixture-donor", "plato.target_model": "fixture-target",
                    "plato.num_layers": "2", "plato.d_source": "4", "plato.d_target": "3"}
            save_file({"weight": w.half(), "mu_x": mx, "mu_y": my, "scale": torch.tensor([2., 3.])},
                      str(path), metadata=meta)
            sha = file_digest(path, 1024*1024)
            alignment = import_alignment_key(path, sha, self.donor, self.target, "paired-v1", meta)
            x = self.test[:12].view(2, 2, 3, 4).half()
            ref = torch.einsum("bnsd,ntd->bnst", x.float() - mx[None, :, None], w) + my[None, :, None]
            ref = ref.transpose(1, 2).flatten(2).half()
            self.assertIs(alignment.on_device("cpu"), alignment)
            for states in (x, x.transpose(1, 2).flatten(2)):
                torch.testing.assert_close(alignment.apply(states, self.donor, self.target, "paired-v1"), ref)
            with self.assertRaisesRegex(ValueError, "projection layers"):
                alignment.apply(x[:, 0], self.donor, self.target, "paired-v1")

    def test_utf8_span_pooling_and_uncovered_tokens(self):
        # UTF-8 byte boundaries of "aé!": the accent occupies bytes 1 and 2.
        states = torch.tensor([[[1., 2.], [4., 5.], [8., 9.]]], dtype=torch.float16)
        donor = [(0, 1), (1, 3), (3, 4)]
        pooled = align_token_states(states, donor, [(0, 3), (3, 4)])
        torch.testing.assert_close(pooled, torch.tensor([[[3., 4.], [8., 9.]]]))
        split = align_token_states(states, donor, [(0, 1), (1, 2), (2, 3), (3, 4)])
        torch.testing.assert_close(split, states[:, [0, 1, 1, 2], :].float())
        with self.assertRaisesRegex(ValueError, "do not cover"):
            align_token_states(states, [(0, 1), (2, 3), (3, 4)], [(0, 3)])

    def test_krea2_prefix_preserves_native_attention_positions(self):
        tokens = {"qwen35_2b": [[(t, 1.0) for t in (248045, 100, 248045, 846, 198, 31, 32)]]}
        states = torch.randn(1, 12, 7, 4)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0]])
        out, meta = Krea2AlignedCLIP._prepare_row(None, states, {"attention_mask": mask}, tokens)
        torch.testing.assert_close(out, states[:, :, 5:])
        self.assertEqual(meta["attention_mask"].tolist(), [[1, 0]])
        with self.assertRaisesRegex(ValueError, "user prefix"):
            Krea2AlignedCLIP._prepare_row(None, states, {}, {"qwen35_2b": [[(1, 1.0)]]})

    def test_h3_text_uses_target_tags_and_pooled_width(self):
        donor = SimpleNamespace(tokenize=lambda text, **options: (text, options))
        route = object.__new__(H3TextAlignedCLIP)
        route.clip = donor
        route.binding = SimpleNamespace(require=lambda actual: None)
        result = H3TextAlignedCLIP.tokenize(route, "a model of a boat", images=None, picture_label="Picture %d: ")
        self.assertEqual(result, ("a model of a boat", {"llama_template": "{}", "return_word_ids": False}))
        with self.assertRaisesRegex(ValueError, "without visual or audio"):
            H3TextAlignedCLIP.tokenize(route, "test", images=torch.ones(1, 4, 4, 3))
        x = torch.rand(2, 4, 6)
        out, meta = H3TextAlignedCLIP._finish_row(route, x, {})
        self.assertIs(out, x)
        torch.testing.assert_close(meta["minimax_token_tags"], torch.ones(2, 4, dtype=torch.long))
        torch.testing.assert_close(meta["pooled_output"], torch.zeros(2, 6))

    def test_route_manifest_checks_model_roles_and_relative_paths(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "route.json"
            data = {"version": 1, "route": "krea2-text", "donor": "Qwen/donor.safetensors",
                    "donor_sha256": A, "key": "keys/projection.safetensors", "key_sha256": B,
                    "target": {"family": "krea2", "weights": B, "configuration": C}}
            path.write_text(json.dumps(data), encoding="utf-8")
            spec = read_route(path)
            self.assertEqual(spec.donor, data["donor"])
            for change in ({"key": "../outside.safetensors"}, {"donor": "https://example.invalid/weights.safetensors"},
                           {"route": "h3-image-text"}, {"donor_sha256": "unpinned"}):
                path.write_text(json.dumps({**data, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_route(path)


if __name__ == "__main__":
    unittest.main()
