#!/usr/bin/env python3
"""Generate synthetic wake word samples via Piper."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request

from pathlib import Path

from common import (
    TrainerConfig,
    add_common_args,
    call_python,
    comma_separated_list,
    pip_install,
    run_cmd,
)


PIPER_REPO = "https://github.com/rhasspy/piper-sample-generator"
MODEL_NAME = "en_US-libritts_r-medium.pt"
MODEL_URL = (
    "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/"
    + MODEL_NAME
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic wake word samples.")
    add_common_args(parser)
    parser.add_argument("--max-samples", type=int, default=50000, help="Total samples to synthesize.")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for Piper generation.")
    parser.add_argument(
        "--length-scales",
        default="0.85,0.95,1.00,1.05,1.15",
        help="Comma-separated list of Piper length_scale values.",
    )
    parser.add_argument("--preview-count", type=int, default=1, help="Quick sanity-check sample count.")
    parser.add_argument("--skip-preview", action="store_true", help="Skip the preview generation step.")
    parser.add_argument("--piper-url", default=PIPER_REPO, help="Piper sample generator repository.")
    parser.add_argument("--piper-branch", default=None, help="Optional Piper branch to checkout.")
    return parser.parse_args()


def safe_clone(repo_url: str, dest: Path, branch: str | None = None, retries: int = 2) -> None:
    if dest.exists() and not (dest / ".git").exists():
        shutil.rmtree(dest, ignore_errors=True)
    if dest.exists():
        return
    for attempt in range(retries + 1):
        try:
            args = ["git", "clone", "--depth", "1", repo_url, str(dest)]
            if branch:
                args = [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    branch,
                    repo_url,
                    str(dest),
                ]
            run_cmd(args)
            break
        except subprocess.CalledProcessError as exc:
            if attempt == retries:
                raise
            print(f"Clone failed ({attempt + 1}/{retries + 1}); retrying in 2s… [{exc}]")
            time.sleep(2)


def ensure_model(models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MODEL_NAME
    if not model_path.exists() or model_path.stat().st_size == 0:
        print(f"Downloading model to {model_path} …")
        with urllib.request.urlopen(MODEL_URL) as response, open(model_path, "wb") as handle:
            shutil.copyfileobj(response, handle)
    return model_path


def install_dependencies() -> None:
    pip_install(
        [
            "piper-tts>=1.2.0",
            "piper-phonemize-cross==1.2.1",
            "soundfile",
            "numpy",
            "onnxruntime-gpu>=1.16.0",
        ]
    )


def verify_onnx_provider() -> None:
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        print(f"ONNX Runtime providers: {providers}")
        if "CUDAExecutionProvider" not in providers:
            print(
                "⚠️ CUDAExecutionProvider not available. Piper will fall back to CPU;"
                " check your NVIDIA container setup if you expected CUDA."
            )
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"⚠️ Could not import onnxruntime to verify providers: {exc}")


def run_generator(cfg: TrainerConfig, args: argparse.Namespace, *, max_samples: int) -> None:
    repo_dir = cfg.piper_repo
    models_dir = repo_dir / "models"
    ensure_model(models_dir)

    cmd = [
        sys.executable,
        str(repo_dir / "generate_samples.py"),
        cfg.wake_word,
        "--model",
        str(models_dir / MODEL_NAME),
        "--max-samples",
        str(max_samples),
        "--batch-size",
        str(args.batch_size),
        "--output-dir",
        str(cfg.generated_samples_dir),
    ]

    length_scales = comma_separated_list(args.length_scales)
    if length_scales:
        cmd += ["--length-scales", *length_scales]

    run_cmd(cmd)


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()
    cfg.generated_samples_dir.mkdir(parents=True, exist_ok=True)

    safe_clone(args.piper_url, cfg.piper_repo, branch=args.piper_branch)
    install_dependencies()
    verify_onnx_provider()

    if not args.skip_preview and args.preview_count > 0:
        run_generator(cfg, args, max_samples=args.preview_count)

    run_generator(cfg, args, max_samples=args.max_samples)


if __name__ == "__main__":
    sys.exit(main())