import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from watermarking.runs import (
    DEFAULT_SEED, Run, capture_rng_state, restore_rng_state, set_seed,
)


def draw() -> tuple[float, ...]:
    values = [random.random(), np.random.normal(), torch.rand(()).item()]
    for device in range(torch.cuda.device_count()):
        values.append(torch.rand((), device=f"cuda:{device}").item())
    if torch.backends.mps.is_available():
        values.append(torch.rand((), device="mps").item())
    return tuple(values)


class TestRun(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(restore_rng_state, capture_rng_state())
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.experiment = self.root / "example"
        self.experiment.mkdir()
        (self.experiment / "train.py").write_text("print('train')\n")
        (self.experiment / "runs").mkdir()
        (self.experiment / "runs/old.py").touch()
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"abc")

        with patch("watermarking.runs._git_version", return_value=("abc123", True)):
            self.run = Run.create(
                self.experiment,
                mode="train",
                config={"seed": 42},
                inputs={"weights": self.weights},
                entrypoint="train.py",
            )

    def test_seed_default_config_override_and_reopening(self) -> None:
        for config, override, expected in (
            ({}, None, DEFAULT_SEED),
            ({"seed": 13}, None, 13),
            ({"seed": 13}, 0, 0),
        ):
            with self.subTest(seed=expected):
                original = config.copy()
                set_seed(expected)
                reference = draw()
                run = Run.create(self.experiment, mode="check", config=config, seed=override)
                self.assertEqual(draw(), reference)
                self.assertEqual(config, original)
                self.assertEqual(Run(run.path).seed, expected)
                meta = json.loads((run.path / "metadata.json").read_bytes())
                self.assertEqual(meta["seed"], expected)

    def test_seed_validation_and_repeatability(self) -> None:
        set_seed(np.int64(13))
        reference = draw()
        set_seed(14)
        self.assertNotEqual(draw(), reference)
        set_seed(13)
        self.assertEqual(draw(), reference)
        for invalid in (-1, 2**32, True, 1.5, "17"):
            with self.assertRaises((ValueError, TypeError)):
                Run.create(self.experiment, mode="check", config={"seed": invalid})

    def test_checkpoint_resumes_random_streams(self) -> None:
        draw()  # also populates the NumPy normal cache
        state = {"step": 7}
        path = self.run.save_checkpoint("resume.pt", state)
        expected = draw(), draw()
        self.assertEqual(state, {"step": 7})
        set_seed(777)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        restore_rng_state(saved["rng"])
        self.assertEqual((draw(), draw()), expected)

    def test_explicit_snapshot_is_preserved(self) -> None:
        snapshot = capture_rng_state()
        expected = draw()
        path = self.run.save_checkpoint("explicit.pt", {"rng": snapshot})
        restore_rng_state(torch.load(path, weights_only=True)["rng"])
        self.assertEqual(draw(), expected)

    def test_reproducibility(self) -> None:
        path = self.run.path
        self.assertEqual(path.parent, self.experiment / "runs")
        meta = json.loads((path / "metadata.json").read_text())
        self.assertEqual(meta["library_commit"], "abc123")
        self.assertTrue(meta["library_dirty"])
        self.assertEqual(meta["experiment_commit"], "abc123")
        self.assertEqual(meta["entrypoint"], "train.py")
        self.assertEqual(
            meta["inputs"]["weights"]["sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

        with ZipFile(path / "library.zip") as archive:
            self.assertIn("watermarking/lbs.py", archive.namelist())
        with ZipFile(path / "experiment.zip") as archive:
            self.assertEqual(archive.namelist(), ["train.py"])
        self.assertTrue((path / "environment.txt").is_file())
        self.assertEqual(json.loads((path / "config.json").read_text()), {"seed": 42})

    def test_training_history_and_checkpoints(self) -> None:
        run = self.run
        run.log("Validation")
        run.log_metrics(1, "train", loss=0.5)
        run.log_metrics(1, "val", bit_acc=0.7)
        rows = (run.path / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(r)["split"] for r in rows], ["train", "val"])
        self.assertIn("Validation", (run.path / "run.log").read_text())

        for step in (1, 2):
            run.save_checkpoint(f"step-{step:08d}.pt", {"step": step})

        with self.assertRaises(FileExistsError):
            run.save_checkpoint("step-00000001.pt", {"step": 3})
        checkpoint = run.path / "checkpoints/step-00000001.pt"
        self.assertEqual(torch.load(checkpoint, weights_only=True)["step"], 1)

    def test_incomplete_run_and_reserved_names(self) -> None:
        for name in ("../config.json", "config.json", "completed.json"):
            with self.assertRaises(ValueError):
                self.run.write_json(name, {})

        with self.assertRaises(ValueError):
            self.run.finish({"loss": float("nan")})
        with self.assertRaises(FileNotFoundError):
            self.run.verify()
        self.assertFalse((self.run.path / "completed.json").exists())

    def test_report_and_download_integrity(self) -> None:
        run = self.run
        run.write_csv("observations.csv", [{"photo": 1, "errors": 2}])
        run.write_json("scores.json", [0.2, 0.3])
        run.save_figure("example.png", Image.new("RGB", (4, 4), "white"))
        run.finish({"loss": 0.4}, report="Проверка")

        with self.assertRaises(RuntimeError):
            run.log_metrics(2, "train", loss=0.3)
        with self.assertRaises(RuntimeError):
            run.finish({"loss": 0.2})

        local = Run(shutil.copytree(run.path, self.root / "local" / run.path.name))
        local.verify()
        report = (local.path / "report.md").read_text()
        self.assertIn("Проверка", report)
        self.assertIn("figures/example.png", report)
        metrics = json.loads((local.path / "summary.json").read_text())
        self.assertEqual(metrics, {"loss": 0.4})

        (local.path / "artifacts/observations.csv").unlink()
        (local.path / "figures/example.png").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "observations.csv.*example.png"):
            local.verify()
