#!/usr/bin/env python3
"""Environment bootstrap for the microWakeWord training workflow."""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from common import (
    TrainerConfig,
    add_common_args,
    call_python,
    ensure_git_repo,
    is_macos,
    pip_install,
)


MICROWAKEWORD_URL = "https://github.com/TaterTotterson/micro-wake-word.git"
PYMICRO_FEATURES_URL = "git+https://github.com/puddly/pymicro-features@puddly/minimum-cpp-version"
AUDIO_METADATA_URL = "git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the training runtime dependencies.")
    add_common_args(parser)
    parser.add_argument("--repo-url", default=MICROWAKEWORD_URL, help="microWakeWord repository to clone.")
    parser.add_argument("--repo-branch", default=None, help="Optional branch or commit to checkout.")
    parser.add_argument("--skip-gpu-check", action="store_true", help="Skip the optional CUDA diagnostics.")
    return parser.parse_args()


def install_platform_dependencies() -> None:
    deps = [AUDIO_METADATA_URL]
    if is_macos():
        deps.insert(0, PYMICRO_FEATURES_URL)
    pip_install(deps)


def ensure_microwakeword(cfg: TrainerConfig, args: argparse.Namespace) -> None:
    ensure_git_repo(args.repo_url, cfg.repo_path, branch=args.repo_branch, depth=1)
    call_python(
        ["-m", "pip", "install", "-e", str(cfg.repo_path), "--root-user-action=ignore"]
    )


def report_accelerator_status() -> None:
    try:
        import torch  # type: ignore

        print("🔧 Torch CUDA Available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("  • Device count:", torch.cuda.device_count())
            print("  • Current device:", torch.cuda.current_device())
            print("  • Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"⚠️  Torch not available: {exc}")

    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        print("\n🔧 ONNX Runtime Providers:")
        print("  •", providers)
        if "CUDAExecutionProvider" not in providers:
            print("⚠️  CUDAExecutionProvider not available — ONNX will use CPU.")
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"⚠️  Could not query ONNX Runtime providers: {exc}")


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    print(f"🥔 Tater Totterson is listening for: '{cfg.wake_word}'")
    print(f"🎯 Target probability cutoff: {cfg.probability_cutoff:.3f}")

    install_platform_dependencies()
    ensure_microwakeword(cfg, args)

    if not args.skip_gpu_check:
        report_accelerator_status()


if __name__ == "__main__":
    sys.exit(main())