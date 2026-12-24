"""Model-free Photo Studio contract tests."""
import importlib.util
from pathlib import Path
import unittest
import torch

spec = importlib.util.spec_from_file_location("photo_nodes", Path(__file__).resolve().parents[1] / "PhotoStudio/photo_nodes.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class PhotoAdjustTests(unittest.TestCase):
    def setUp(self):
        self.node = mod.PoroshPhotoAdjust()
        self.image = torch.rand(2, 8, 12, 4, generator=torch.Generator().manual_seed(42))

    def test_identity(self):
        self.assertIs(self.node.run(self.image)[0], self.image)

    def test_mask_and_alpha(self):
        mask = torch.zeros(1, 8, 12)
        mask[:, :, 6:] = 1
        out, = self.node.run(self.image, brightness=.5, mask=mask)
        torch.testing.assert_close(out[:, :, :6], self.image[:, :, :6], rtol=0, atol=0)
        torch.testing.assert_close(out[..., 3], self.image[..., 3], rtol=0, atol=0)
        torch.testing.assert_close(out[:, :, 6:, :3], self.image[:, :, 6:, :3] * .5)
        self.assertEqual(out.shape, self.image.shape)

    def test_reject_invalid(self):
        for kw in ({"gamma": float("nan")}, {"mask": torch.zeros(3, 8, 12)}, {"strength": 2}):
            with self.assertRaises(ValueError):
                self.node.run(self.image, **kw)

    def test_no_mutation(self):
        original = self.image.clone()
        self.node.run(self.image, saturation=0., contrast=1.5)
        torch.testing.assert_close(self.image, original, rtol=0, atol=0)

if __name__ == "__main__":
    unittest.main()
