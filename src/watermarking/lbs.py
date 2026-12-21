"""Differentiable latent boundary splicing (LBS)."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def mix_latents(foreground: Tensor, background: Tensor, mask: Tensor) -> Tensor:
    """Mix BCHW latents by foreground coverage in each cell of a B1HW mask."""
    if foreground.ndim != 4 or foreground.shape != background.shape:
        raise ValueError("Expected equally shaped BCHW latents")
    if mask.ndim != 4 or mask.shape[:2] != (foreground.shape[0], 1):
        raise ValueError("Expected one single-channel object mask per image")

    alpha = F.interpolate(
        mask.to(foreground), size=foreground.shape[-2:], mode="area"
    )
    return foreground * alpha + background * (1 - alpha)


def reconstruct(
    vae: nn.Module,
    marked: Tensor,
    *,
    mask: Tensor | None = None,
    donor: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return reconstructed RGB and original raw latents for a frozen FP32 VAE.

    Supply both mask and donor for LBS. Omit both for the VAE control.
    Input images are RGB in [0,1]. Only the donor branch stops gradients.
    """
    if (mask is None) != (donor is None):
        raise ValueError("Provide both mask and donor or neither")
    if marked.ndim != 4 or marked.shape[1] != 3:
        raise ValueError("Expected B3HW RGB images")

    with torch.autocast(marked.device.type, enabled=False):
        original = vae.encode(2 * marked.float() - 1).latent_dist.mode()
        mixed = original

        if donor is not None and mask is not None:
            if donor.shape != marked.shape or mask.shape != marked[:, :1].shape:
                raise ValueError("Donor and mask must match the marked images")

            with torch.no_grad():
                background = vae.encode(2 * donor.float() - 1).latent_dist.mode()
            mixed = mix_latents(original, background, mask)

        rgb = ((vae.decode(mixed).sample + 1) / 2).clamp(0, 1)

    return rgb, original
