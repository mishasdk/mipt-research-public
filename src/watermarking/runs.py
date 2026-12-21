"""Portable experiment artifacts for notebooks and scripts. One writer per run."""

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from PIL import Image

Record = Mapping[str, object]
SCHEMA_VERSION = 1
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> int:
    """Reset Python, NumPy's global RandomState and PyTorch on all devices.

    Use the returned value for explicit generators (e.g. default_rng(seed))
    and estimators with a random_state argument. A seed alone cannot ensure
    identical kernels across GPUs or change a running Python's hash seed.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # includes the default CUDA and MPS generators
    return seed


def capture_rng_state() -> dict[str, Any]:
    """Capture global streams in a torch.load(weights_only=True) safe form."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Resume checkpoint['rng'] after constructing the model and optimizer."""
    cuda = state.get("cuda")
    if cuda is None and "gpu" in state:  # single-device checkpoints from #32
        cuda = [state["gpu"]]
    if cuda is not None and len(cuda) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs from the saved RNG state")
    if "mps" in state and not torch.backends.mps.is_available():
        raise ValueError("Saved RNG state requires MPS")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if cuda is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


class Figure(Protocol):
    """The subset of Matplotlib's Figure API needed to export a plot."""

    def savefig(self, fname: Path, *, format: str) -> None: ...


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_version(directory: Path) -> tuple[str | None, bool | None]:
    """Report HEAD and local changes scoped to the source directory."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(directory), *args]
        return subprocess.check_output(
            command, text=True, stderr=subprocess.PIPE
        ).strip()

    try:
        # An ignored installation in .venv must not inherit the enclosing HEAD.
        files = git("ls-files", "--cached", "--others", "--exclude-standard", ".")
        if not files:
            return None, None

        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=all", "--", ".")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(dirty)


def _snapshot(source: Path, target: Path, *, prefix: str = "") -> None:
    """Archive source files only. Skip run history, local environments and data."""
    excluded = {"runs", "data", "build", "dist", "__pycache__", "venv"}
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for folder, dirs, names in os.walk(source):
            dirs[:] = [
                d for d in dirs if not d.startswith(".") and d not in excluded
            ]
            for name in sorted(names):
                path = Path(folder) / name
                if path.is_symlink() or name.startswith("."):
                    continue
                if path.suffix in {".py", ".ipynb", ".sh"} or name in {
                    "requirements.txt", "pyproject.toml", "uv.lock",
                }:
                    archive.write(path, Path(prefix) / path.relative_to(source))


@contextmanager
def _atomic(path: Path) -> Iterator[Path]:
    """Keep the previous artifact intact if writing its replacement fails."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, data: object) -> None:
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with _atomic(path) as temporary:
        temporary.write_text(text + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Run:
    """One run directory. Reopen a local or downloaded run with Run(path)."""

    path: Path

    @property
    def seed(self) -> int:
        """Effective seed, also available when reopening a saved run."""
        return json.loads((self.path / "config.json").read_bytes())["seed"]

    @classmethod
    def create(
        cls,
        experiment: Path,
        *,
        mode: str,
        config: Record,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        metadata: Record | None = None,
        inputs: Mapping[str, Path] | None = None,
        entrypoint: str | None = None,
    ) -> "Run":
        """Seed global generators and capture the run before computation.

        An explicit seed overrides config["seed"] for a separate trial.
        Otherwise use the configured seed, falling back to DEFAULT_SEED.
        """
        if not mode.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Use a short mode name without path separators")

        experiment = experiment.resolve(strict=True)
        resolved_seed = set_seed(
            seed if seed is not None else config.get("seed", DEFAULT_SEED)
        )
        started = _now()
        run_id = f"{mode}-{started:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
        source = Path(__file__).resolve().parent
        commit, dirty = _git_version(source)
        exp_commit, exp_dirty = _git_version(experiment)

        device = torch.device(device)
        accelerator = device.type
        if device.type == "cuda":
            accelerator = torch.cuda.get_device_name(device)

        provenance = dict(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            experiment=experiment.name,
            mode=mode,
            seed=resolved_seed,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            utc=started.isoformat(),
            entrypoint=entrypoint,
            experiment_commit=exp_commit,
            experiment_dirty=exp_dirty,
            library_commit=commit,
            library_dirty=dirty,
            python=sys.version,
            platform=platform.platform(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            device=str(device),
            accelerator=accelerator,
            inputs={
                key: {"path": str(path.resolve()), "sha256": _sha256(path)}
                for key, path in (inputs or {}).items()
            },
            extra=dict(metadata or {}),
        )
        environment = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        )

        run = cls(experiment / "runs" / run_id)
        run.path.mkdir(parents=True, exist_ok=False)
        for directory in ("checkpoints", "figures", "artifacts"):
            (run.path / directory).mkdir()

        _write_json(run.path / "config.json", dict(config, seed=resolved_seed))
        _write_json(run.path / "metadata.json", provenance)
        (run.path / "environment.txt").write_text(environment, encoding="utf-8")
        _snapshot(experiment, run.path / "experiment.zip")
        _snapshot(source, run.path / "library.zip", prefix=source.name)

        if entrypoint is not None:
            with ZipFile(run.path / "experiment.zip") as archive:
                if entrypoint not in archive.namelist():
                    raise ValueError(f"Entry point missing from snapshot: {entrypoint}")

        run.log(f"Started {run_id}")
        return run

    def _check_active(self) -> None:
        if (self.path / "completed.json").exists():
            raise RuntimeError(f"Run already completed: {self.path.name}")

    def _artifact(self, directory: str, name: str) -> Path:
        self._check_active()
        if not name or Path(name).name != name or name.startswith("."):
            raise ValueError("Expected a file name without path separators")

        if directory == "artifacts" and name in {
            "config.json", "metadata.json", "summary.json", "completed.json"
        }:
            raise ValueError(f"Reserved run filename: {name}")

        path = self.path / directory / name
        if path.exists():
            raise FileExistsError(path)
        return path

    def log(self, message: str) -> None:
        """Append a timestamped progress message to run.log."""
        self._check_active()
        with (self.path / "run.log").open("a", encoding="utf-8") as file:
            file.write(f"{_now().isoformat()} {message}\n")

    def log_metrics(self, step: int, split: str, **values: float) -> None:
        """Append raw measurements with the global optimizer step and split."""
        self._check_active()
        if step < 0 or not split or not values:
            raise ValueError("Expected a nonnegative step, split and metrics")

        record = dict(utc=_now().isoformat(), step=step, split=split, **values)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with (self.path / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def write_json(self, name: str, data: object) -> None:
        """Save supplementary JSON under artifacts/."""
        _write_json(self._artifact("artifacts", name), data)

    def write_csv(self, name: str, rows: Sequence[Record]) -> None:
        """Save observations under artifacts/ using the first record's field order."""
        if not rows:
            raise ValueError("Expected at least one observation")

        with _atomic(self._artifact("artifacts", name)) as path:
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def save_checkpoint(self, name: str, state: Record) -> Path:
        """Save model state and global RNG positions without overwriting files.

        An explicit rng snapshot is preserved. Save custom generator and
        sampler states separately if they aren't derived from seed and step.
        """
        path = self._artifact("checkpoints", name)
        payload = dict(state)
        if "rng" not in payload:
            payload["rng"] = capture_rng_state()
        with _atomic(path) as temporary:
            torch.save(payload, temporary)
        self.log(f"Saved checkpoints/{name}")
        return path

    def save_figure(self, name: str, figure: Figure | Image.Image) -> Path:
        """Write a Matplotlib figure or a Pillow image to figures/ as PNG."""
        path = self._artifact("figures", name)
        if path.suffix.lower() != ".png":
            raise ValueError("Use a .png filename")

        with _atomic(path) as temporary:
            if isinstance(figure, Image.Image):
                figure.save(temporary, format="PNG")
            else:
                figure.savefig(temporary, format="png")
        return path

    def _checksums(self) -> dict[str, str]:
        marker = self.path / "completed.json"
        return {
            file.relative_to(self.path).as_posix(): _sha256(file)
            for file in sorted(self.path.rglob("*"))
            if file.is_file() and file != marker
        }

    def finish(self, summary: Record, *, report: str = "") -> None:
        """Write key metrics and a readable report, then seal the run for transfer."""
        self._check_active()
        if not summary:
            raise ValueError("Provide the key metrics of the run")
        _write_json(self.path / "summary.json", dict(summary))

        lines = [f"# {self.path.name}", "", report, "", "## Метрики", ""]
        lines.extend(f"- {key} — {value}" for key, value in summary.items())
        plots = sorted((self.path / "figures").glob("*.png"))
        if plots:
            lines.extend(["", "## Графики и примеры", ""])
            lines.extend(f"![{p.stem}](<figures/{p.name}>)" for p in plots)
        with _atomic(self.path / "report.md") as path:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        self.log("Completed")
        completed = dict(
            schema_version=SCHEMA_VERSION,
            run_id=self.path.name,
            utc=_now().isoformat(),
            sha256=self._checksums(),
        )
        _write_json(self.path / "completed.json", completed)

    def verify(self) -> None:
        """Raise on an incomplete, missing or changed artifact after transfer."""
        marker = self.path / "completed.json"
        completed = json.loads(marker.read_text(encoding="utf-8"))
        expected = completed["sha256"]
        actual = self._checksums()
        errors = [
            name for name, digest in expected.items() if actual.get(name) != digest
        ]
        if errors:
            raise ValueError(f"Artifact checksum mismatch: {', '.join(errors)}")
