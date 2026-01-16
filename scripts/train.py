#!/usr/bin/env python3
"""Train the microWakeWord model with optional GPU/CPU fallback."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import textwrap

from common import TrainerConfig, add_common_args


MODEL_ARGS = [
    "mixednet",
    "--pointwise_filters",
    "64,64,64,64",
    "--repeat_in_block",
    "1,1,1,1",
    "--mixconv_kernel_sizes",
    "[5], [7,11], [9,15], [23]",
    "--residual_connection",
    "0,0,0,0",
    "--first_conv_filters",
    "32",
    "--first_conv_kernel_size",
    "5",
    "--stride",
    "2",
]

OOM_MARKERS = (
    "resourceexhaustederror",
    "resource exhausted",
    "oom",
    "out of memory",
    "cuda_error_out_of_memory",
    "cudnn",
    "failed to allocate",
    "blas xgemm",
    "cublas",
    "internalerror: cuda",
    "failed call to cuinit",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the microWakeWord model.")
    add_common_args(parser)
    parser.add_argument(
        "--training-config",
        default=None,
        help="Path to training_parameters.yaml (defaults to workspace file).",
    )
    parser.add_argument(
        "--skip-cpu-fallback",
        action="store_true",
        help="Do not retry on CPU if the GPU run fails with OOM.",
    )
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        help="Additional arguments passed to microwakeword.model_train_eval.",
    )
    return parser.parse_args()


def stream_training(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        universal_newlines=True,
    )
    full_log: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        full_log.append(line)
        if line.startswith("Validation Batch #"):
            continue
        print(line, end="")
    returncode = proc.wait()
    return returncode, "".join(full_log)


def run_training(cfg: TrainerConfig, args: argparse.Namespace) -> None:
    training_config = args.training_config or str(cfg.training_config_path)
    base_env = os.environ.copy()
    base_env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    base_env.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
    base_env.setdefault("NVIDIA_TF32_OVERRIDE", "1")
    base_env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    base_env.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

    extra_args = args.extra_args or []
    train_args = [
        sys.executable,
        "-m",
        "microwakeword.model_train_eval",
        "--training_config",
        training_config,
        "--train",
        "1",
        "--restore_checkpoint",
        "1",
        "--test_tf_nonstreaming",
        "0",
        "--test_tflite_nonstreaming",
        "0",
        "--test_tflite_nonstreaming_quantized",
        "0",
        "--test_tflite_streaming",
        "0",
        "--test_tflite_streaming_quantized",
        "1",
        "--use_weights",
        "best_weights",
        *MODEL_ARGS,
        *extra_args,
    ]

    print("→", " ".join(train_args))
    rc, log = stream_training(train_args, base_env)
    if rc == 0:
        print("✅ Training and testing complete (GPU path).")
        return

    if args.skip_cpu_fallback:
        raise RuntimeError("Training failed and CPU fallback is disabled.\n" + log)

    log_lower = log.lower()
    looks_like_oom = any(marker in log_lower for marker in OOM_MARKERS)
    if not looks_like_oom:
        raise RuntimeError("Training failed (not an OOM).\n" + log)

    print("⚠️ GPU run failed with OOM markers, retrying on CPU…")
    cpu_env = base_env.copy()
    cpu_env["CUDA_VISIBLE_DEVICES"] = ""
    rc_cpu, log_cpu = stream_training(train_args, cpu_env)
    if rc_cpu == 0:
        print("✅ Training and testing complete (CPU fallback).")
        return
    raise RuntimeError(
        "Training failed on BOTH GPU and CPU.\n\n" + textwrap.indent(log_cpu or "(no output)", prefix="  ")
    )


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()
    run_training(cfg, args)


if __name__ == "__main__":
    main()