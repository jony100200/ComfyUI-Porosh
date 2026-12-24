"""CPU-only regression tests; no weights, network or GPU required."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

# Avoid loading the ComfyUI extension while testing independent modules.
pkg = types.ModuleType("porosh_alpha_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
core = importlib.import_module(pkg.__name__ + ".AlphaStudio.alpha_core")
nodes = importlib.import_module(pkg.__name__ + ".AlphaStudio.alpha_nodes")


class AlphaCoreTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((32, 32, 3), np.float32)
        self.rgb[:] = (.2, .4, .6)
        self.alpha = np.zeros((32, 32), np.float32)
        self.alpha[8:24, 8:24] = .5
        self.alpha[9:23, 9:23] = 1

    def test_clean_edges_no_change(self):
        result, report = core.refine_edges(self.rgb, self.alpha)
        self.assertIs(result, self.rgb)
        self.assertEqual(report["suspect_pixels"], 0)

    def test_halo_detection_repair_preserves_alpha_and_core(self):
        self.rgb[8, 8:24] = 1
        original = self.rgb.copy()
        alpha_before = self.alpha.copy()
        fixed, report = core.refine_edges(self.rgb, self.alpha, strength=1)
        self.assertGreater(report["changed_pixels"], 0)
        self.assertLess(fixed[8, 12].mean(), original[8, 12].mean())
        np.testing.assert_array_equal(self.rgb, original)
        np.testing.assert_array_equal(self.alpha, alpha_before)
        np.testing.assert_array_equal(fixed[self.alpha == 1], original[self.alpha == 1])
        np.testing.assert_array_equal(fixed[self.alpha == 0], original[self.alpha == 0])

    def test_inspect_is_non_destructive(self):
        self.rgb[8, 8:24] = 1
        result, report = core.refine_edges(self.rgb, self.alpha, repair=False)
        self.assertIs(result, self.rgb)
        self.assertGreater(report["suspect_pixels"], 0)
        self.assertEqual(report["changed_pixels"], 0)

    def test_no_opaque_core_does_not_destroy_translucency(self):
        alpha = np.full_like(self.alpha, .4)
        result, report = core.refine_edges(self.rgb, alpha)
        self.assertIs(result, self.rgb)
        self.assertEqual(report["changed_pixels"], 0)

    def test_trimap_preserves_unknown_edges(self):
        tri = core.trimap_from_alpha(self.alpha, 2)
        self.assertEqual(tri[0, 0], 0)
        self.assertEqual(tri[16, 16], 255)
        self.assertTrue(np.all(tri[self.alpha == .5] == 128))

    def test_invalid_geometry_and_nan_rejected(self):
        with self.assertRaises(ValueError):
            core.refine_edges(self.rgb, self.alpha[:8])
        self.rgb[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            core.refine_edges(self.rgb, self.alpha)

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            core.trimap_from_alpha(self.alpha, 0)
        with self.assertRaises(ValueError):
            core.refine_edges(self.rgb, self.alpha, strength=float("nan"))

    def test_refine_node_outputs_straight_rgba(self):
        rgb = torch.from_numpy(self.rgb)[None]
        alpha = torch.from_numpy(self.alpha)[None]
        result, opacity, rgba, report = nodes.PoroshAlphaRefine().run(
            rgb, alpha, "Detect only", 3, .75, .12)
        torch.testing.assert_close(result, rgb)
        torch.testing.assert_close(opacity, alpha)
        torch.testing.assert_close(rgba[..., 3], alpha)
        torch.testing.assert_close(rgba[..., :3], rgb)

    def test_extract_node_with_mock_backend(self):
        with patch.object(nodes, "extract_alphaanything",
                          return_value=(self.rgb, self.alpha)) as backend:
            _, opacity, rgba, report = nodes.PoroshAlphaExtract().run(
                torch.from_numpy(self.rgb)[None], "main object", "", "", "cpu", 42)
        backend.assert_called_once()
        self.assertEqual(tuple(rgba.shape), (1, 32, 32, 4))
        torch.testing.assert_close(opacity, torch.from_numpy(self.alpha)[None])
        self.assertIn("source_pixels_preserved", report)

    def test_refine_rejects_wrong_mask_polarity_shape(self):
        with self.assertRaises(ValueError):
            nodes.PoroshAlphaRefine().run(torch.from_numpy(self.rgb)[None],
                                         torch.zeros(1, 8, 8), "Detect only", 3, .75, .12)

    def test_temporal_node_preserves_rgb_core_and_overlapped_chunk(self):
        rgb = np.stack([self.rgb]*3)
        alpha = np.stack([self.alpha]*3)
        alpha[1, 8, 8:24] = .8
        alpha[2, 8, 8:24] = .52
        result, opacity, rgba, _ = nodes.PoroshAlphaRefine().run(
            torch.from_numpy(rgb), torch.from_numpy(alpha), "Temporal opacity", 3, .5, .12)
        torch.testing.assert_close(result, torch.from_numpy(rgb))
        torch.testing.assert_close(rgba[..., 3], opacity)
        np.testing.assert_array_equal(opacity.numpy()[alpha == 1], alpha[alpha == 1])
        np.testing.assert_array_equal(opacity.numpy()[alpha == 0], alpha[alpha == 0])
        self.assertAlmostEqual(float(opacity[1, 8, 12]), .65, places=5)
        chunk, _ = core.stabilize_opacity(rgb[1:], alpha[1:], strength=.5)
        np.testing.assert_array_equal(chunk[1], opacity.numpy()[2])

    def test_temporal_scene_cut_does_not_leak_previous_opacity(self):
        alpha = np.stack([self.alpha]*2)
        alpha[0, 8, 8:24] = .4
        rgb = np.stack([np.zeros_like(self.rgb), np.ones_like(self.rgb)])
        stabilized, report = core.stabilize_opacity(rgb, alpha)
        np.testing.assert_array_equal(stabilized, alpha)
        self.assertEqual(report["rejected_frame_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
