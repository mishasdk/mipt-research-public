import os
import unittest
from pathlib import Path

import torch

if os.getenv("WAM_WEIGHTS"):
    from watermarking.wam import load_wam


class TestWAM(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("WAM_WEIGHTS"), "Requires the Meta checkout and WAM_WEIGHTS"
    )
    def test_pinned_model(self) -> None:
        model = load_wam(Path(os.environ["WAM_WEIGHTS"]), trainable=True)
        self.assertFalse(model.training)
        self.assertTrue(all(p.requires_grad for p in model.embedder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.detector.parameters()))
        self.assertEqual(sum(p.requires_grad for p in model.parameters()), 429)

        with torch.inference_mode():
            image = torch.zeros(1, 3, 256, 256)
            residual = model.embedder(image, torch.zeros(1, 32))
            self.assertEqual(residual.shape, image.shape)
            self.assertEqual(model.detect(image)["preds"].shape, (1, 33, 256, 256))
