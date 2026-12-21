import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image

from watermarking.coco import CocoObjects, fetch_coco


class TestCOCO(unittest.TestCase):
    @patch("watermarking.coco.subprocess.run")
    def test_explicit_download_uses_dvc(self, run: Mock) -> None:
        repo = Path("repo")
        root = fetch_coco(repo, "val2017")

        run.assert_called_once_with(
            ["dvc", "repro", "extract_val", "extract_annotations"],
            cwd=repo,
            check=True,
        )
        self.assertEqual(root, repo / "data/raw/coco2017")

    def test_polygon_and_crowd_masks_on_the_same_photo(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            image = root / "val2017/photo.jpg"
            Image.new("RGB", (4, 4), "white").save(image)

            doc = {
                "images": [dict(id=1, file_name=image.name, width=4, height=4)],
                "categories": [dict(id=1, name="object")],
                "annotations": [
                    dict(
                        id=2, image_id=1, category_id=1, iscrowd=0,
                        segmentation=[[0, 0, 2, 0, 2, 4, 0, 4]],
                    ),
                    dict(
                        id=3, image_id=1, category_id=1, iscrowd=1,
                        segmentation={"size": [4, 4], "counts": [8, 8]},
                    ),
                ],
            }
            path = root / "annotations/instances_val2017.json"
            path.write_text(json.dumps(doc), encoding="utf-8")

            native = CocoObjects(root, "val2017")
            self.assertEqual(native.annotation_ids, [2, 3])
            self.assertEqual(native[0][0].shape, (3, 4, 4))

            resized = CocoObjects(root, "val2017", size=2)
            rgb, left = resized[0]
            _, right = resized[1]
            torch.testing.assert_close(rgb, torch.ones(3, 2, 2))
            torch.testing.assert_close(left, torch.tensor([[[1., 0.], [1., 0.]]]))
            torch.testing.assert_close(right, 1 - left)
