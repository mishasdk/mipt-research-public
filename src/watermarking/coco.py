"""COCO 2017 images and instance masks in the official COCO format."""

import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

ImageSplit = Literal["train2017", "val2017", "test2017"]
InstanceSplit = Literal["train2017", "val2017"]


def fetch_coco(repo: Path, split: ImageSplit) -> Path:
    """Run the project's DVC stages for one split and available annotations."""
    stages = {
        "train2017": "extract_train",
        "val2017": "extract_val",
        "test2017": "extract_test",
    }
    targets = [stages[split]]
    if split != "test2017":
        targets.append("extract_annotations")

    subprocess.run(["dvc", "repro", *targets], cwd=repo, check=True)
    return repo / "data/raw/coco2017"


class CocoObjects(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """One image and mask per official annotation, including crowd regions.

    Returns float32 RGB [3,H,W] in [0,1] and a binary mask [1,H,W].
    Keep native resolution unless a square output size is requested.
    Use coco.anns[annotation_ids[index]] to inspect the COCO annotation.
    """

    def __init__(
        self,
        root: Path,
        split: InstanceSplit,
        *,
        size: int | None = None,
    ) -> None:
        if split not in ("train2017", "val2017"):
            raise ValueError(f"No public instance annotations for {split}")
        if size is not None and size <= 0:
            raise ValueError("Image size must be positive")

        annotations = root / "annotations" / f"instances_{split}.json"
        self.coco = COCO(str(annotations))
        self.annotation_ids = self.coco.getAnnIds()
        self.image_dir = (root / split).resolve()
        self.size = (size, size) if size is not None else None

    def __len__(self) -> int:
        return len(self.annotation_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        annotation = self.coco.anns[self.annotation_ids[index]]
        image = self.coco.imgs[annotation["image_id"]]
        path = (self.image_dir / image["file_name"]).resolve()
        if not path.is_relative_to(self.image_dir):
            raise ValueError(f"Invalid COCO image path: {path}")

        with Image.open(path) as source:
            if source.size != (image["width"], image["height"]):
                raise ValueError(f"Unexpected image dimensions: {path}")
            rgb = source.convert("RGB")

        mask = Image.fromarray(self.coco.annToMask(annotation))
        if self.size is not None:
            rgb = rgb.resize(self.size, Image.Resampling.LANCZOS)
            mask = mask.resize(self.size, Image.Resampling.NEAREST)

        return (
            torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255,
            torch.from_numpy(np.array(mask)).unsqueeze(0).float(),
        )
