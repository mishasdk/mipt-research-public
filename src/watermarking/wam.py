"""Build the reference Watermark Anything model with WAM MIT weights."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import nn
from watermark_anything import models
from watermark_anything.augmentation.augmenter import Augmenter
from watermark_anything.data.transforms import normalize_img, unnormalize_img
from watermark_anything.modules.jnd import JND

WAM_REVISION = "2c08af04d037d5667c02f6ddebbda9ff04581c3e"
WAM_SHA256 = "90ef232384e023bd63245eb0c131abd69d2afc7b8f17a71ccedceb542bf009e2"


def _verify_inputs(repo: Path, weights: Path) -> None:
    def git(*args: str) -> str:
        command = ["git", "-C", str(repo), *args]
        return subprocess.check_output(command, text=True).strip()

    if git("rev-parse", "HEAD") != WAM_REVISION:
        raise ValueError(f"Expected Watermark Anything revision {WAM_REVISION}")

    paths = ("configs", "watermark_anything", "checkpoints/params.json")
    if git("status", "--porcelain", "--", *paths):
        raise ValueError("Modified upstream WAM code or configuration")

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WAM_SHA256:
            raise ValueError("Expected the original WAM MIT checkpoint")


def load_wam(
    weights: Path,
    *,
    device: str | torch.device = "cpu",
    trainable: bool = False,
) -> nn.Module:
    """Build 32-bit WAM from the pinned Meta checkout on PYTHONPATH.

    Evaluation mode is independent of gradient tracking.
    Fine-tuning enables only the embedder and detector.
    """
    repo = Path(models.__file__).resolve().parents[2]
    _verify_inputs(repo, weights)
    params = json.loads((repo / "checkpoints/params.json").read_bytes())

    # Resolve Meta's relative configuration paths without changing the notebook cwd.
    embedder = OmegaConf.load(repo / params["embedder_config"])
    extractor = OmegaConf.load(repo / params["extractor_config"])
    attenuation = OmegaConf.load(repo / params["attenuation_config"])
    augmentation = OmegaConf.load(repo / params["augmentation_config"])
    encoder_name = params["embedder_model"]
    decoder_name = params["extractor_model"]

    model = models.Wam(
        embedder=models.build_embedder(
            encoder_name, embedder[encoder_name], params["nbits"],
        ),
        detector=models.build_extractor(
            extractor.model,
            extractor[decoder_name],
            params["img_size"],
            params["nbits"],
        ),
        augmenter=Augmenter(**augmentation),
        attenuation=JND(
            **attenuation[params["attenuation"]],
            preprocess=unnormalize_img,
            postprocess=normalize_img,
        ),
        scaling_w=params["scaling_w"],
        scaling_i=params["scaling_i"],
    )

    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)

    if trainable:
        model.embedder.requires_grad_(True)
        model.detector.requires_grad_(True)

    return model
