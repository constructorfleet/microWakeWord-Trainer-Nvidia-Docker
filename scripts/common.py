#!/usr/bin/env python3
"""Shared helpers for the microWakeWord training workflow scripts."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Defaults mirror the original notebook values but allow environment overrides.
DEFAULT_WAKE_WORD = os.environ.get("WAKE_WORD", "tater")
DEFAULT_PROBABILITY_CUTOFF = float(os.environ.get("TARGET_PROBABILITY_CUTOFF", "0.985"))
DEFAULT_WORKSPACE = Path(os.environ.get("MICROWAKEWORD_WORKSPACE", "."))
DEFAULT_REPO_PATH = Path(os.environ.get("MICROWAKEWORD_REPO", "/data/microWakeWord"))


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Attach core CLI arguments shared by all workflow scripts."""

    parser.add_argument(
        "--wake-word",
        default=DEFAULT_WAKE_WORD,
        help="Wake word to synthesize and train (default: %(default)s).",
    )
    parser.add_argument(
        "--probability-cutoff",
        type=float,
        default=DEFAULT_PROBABILITY_CUTOFF,
        help="Target probability cutoff used when exporting metadata (default: %(default)s).",
    )
    parser.add_argument(
        "--workspace",
        default=str(DEFAULT_WORKSPACE),
        help="Workspace for generated assets (default: current directory).",
    )
    parser.add_argument(
        "--repo-path",
        default=str(DEFAULT_REPO_PATH),
        help="Location for the microwakeword source checkout (default: %(default)s).",
    )


@dataclass
class TrainerConfig:
    """Container for paths and common knobs shared across scripts."""

    wake_word: str
    probability_cutoff: float
    workspace: Path
    repo_path: Path
    piper_repo: Path | None = None

    def __post_init__(self) -> None:
        self.workspace = self.workspace.expanduser().resolve()
        self.repo_path = self.repo_path.expanduser().resolve()
        if self.piper_repo is None:
            self.piper_repo = self.workspace / "piper-sample-generator"

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrainerConfig":
        return cls(
            wake_word=args.wake_word,
            probability_cutoff=args.probability_cutoff,
            workspace=Path(args.workspace),
            repo_path=Path(args.repo_path),
            piper_repo=getattr(args, "piper_repo", None),
        )

    def ensure_workspace(self) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)

    @property
    def generated_samples_dir(self) -> Path:
        return self.workspace / "generated_samples"

    @property
    def muffled_samples_dir(self) -> Path:
        return self.workspace / "generated_samples_muffled"

    @property
    def personal_samples_dir(self) -> Path:
        return self.workspace / "personal_samples"

    @property
    def similar_phonemes_dir(self) -> Path:
        return self.workspace / "similar_phonemes_samples"

    @property
    def augmented_features_dir(self) -> Path:
        return self.workspace / "generated_augmented_features"

    @property
    def augmented_muffled_dir(self) -> Path:
        return self.workspace / "generated_augmented_features_muffled"

    @property
    def personal_augmented_dir(self) -> Path:
        return self.workspace / "personal_augmented_features"

    @property
    def fsd50k_features_dir(self) -> Path:
        return self.workspace / "fsd50k_features"

    @property
    def similar_phonemes_features_dir(self) -> Path:
        return self.workspace / "similar_phonemes_features"

    @property
    def negative_dataset_dir(self) -> Path:
        return self.workspace / "negative_datasets"

    @property
    def training_config_path(self) -> Path:
        return self.workspace / "training_parameters.yaml"


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Execute a subprocess while echoing its command line."""

    printable_cwd = f" (cwd={cwd})" if cwd else ""
    print("→", " ".join(cmd) + printable_cwd)
    result = subprocess.run(cmd, cwd=cwd, env=env, check=check)
    return result


def call_python(args: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Convenience wrapper for invoking the active interpreter."""

    return run_cmd([sys.executable, *args], **kwargs)


def pip_install(packages: Iterable[str]) -> None:
    """Install the requested packages with pip."""

    package_list = list(packages)
    if not package_list:
        return
    call_python(["-m", "pip", "install", "--upgrade", "pip"], check=False)
    call_python(["-m", "pip", "install", *package_list])


def is_macos() -> bool:
    return platform.system() == "Darwin"


def ensure_git_repo(url: str, dest: Path, *, branch: str | None = None, depth: int = 1) -> None:
    """Clone a repository if missing and optionally checkout a branch."""

    if not dest.exists():
        args = ["git", "clone"]
        if depth > 0:
            args += ["--depth", str(depth)]
        if branch:
            args += ["--branch", branch]
        args += [url, str(dest)]
        run_cmd(args)
    elif branch:
        run_cmd(["git", "fetch", "origin", branch], cwd=dest)
    if branch:
        run_cmd(["git", "checkout", branch], cwd=dest)


def comma_separated_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]
