import unittest
from types import SimpleNamespace

import torch

from watermarking.lbs import mix_latents, reconstruct


class IdentityVAE(torch.nn.Module):
    """Expose the same interfaces as AutoencoderKL without model downloads."""

    def encode(self, image: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: image))

    def decode(self, latent: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(sample=latent)


class TestLBS(unittest.TestCase):
    def test_fractional_coverage_and_endpoints(self) -> None:
        fg = torch.full((1, 4, 1, 3), 10.0)
        bg = torch.full_like(fg, 2)
        mask = torch.tensor([[[[0, 0, 1, 0, 1, 1], [0, 0, 0, 0, 1, 1]]]])
        expected = torch.tensor([2., 4., 10.]).expand_as(fg)
        torch.testing.assert_close(mix_latents(fg, bg, mask), expected)

    def test_reconstruction_and_gradients(self) -> None:
        marked = torch.full((1, 3, 2, 2), 0.75, requires_grad=True)
        donor = torch.full_like(marked, 0.25, requires_grad=True)
        mask = torch.tensor([[[[1., 0.], [0., 1.]]]])
        vae = IdentityVAE()

        pure, z = reconstruct(vae, marked)
        torch.testing.assert_close(pure, marked)
        torch.testing.assert_close(z, 2 * marked - 1)

        result, raw = reconstruct(vae, marked, mask=mask, donor=donor)
        torch.testing.assert_close(raw, z)
        torch.testing.assert_close(result, marked * mask + donor * (1 - mask))

        result.sum().backward()
        torch.testing.assert_close(marked.grad, mask.expand_as(marked))
        self.assertIsNone(donor.grad)

    def test_no_accidental_broadcast_or_missing_donor(self) -> None:
        x = torch.zeros(2, 3, 4, 4)
        mask = torch.ones(1, 1, 4, 4)
        with self.assertRaises(ValueError):
            mix_latents(x, x, mask)
        with self.assertRaises(ValueError):
            reconstruct(IdentityVAE(), x, mask=mask)
