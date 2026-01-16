#!/usr/bin/env python3
"""High-level orchestrator that mirrors the original notebook flow."""

from __future__ import annotations

import argparse
import subprocess
import sys

from pathlib import Path

from common import TrainerConfig, add_common_args


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute the full microWakeWord pipeline.")
    add_common_args(parser)
    parser.add_argument("--max-samples", type=int, default=50000, help="Synthetic sample count.")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for Piper generation.")
    parser.add_argument(
        "--length-scales",
        default="0.85,0.95,1.00,1.05,1.15",
        help="Length-scale sweep passed to Piper.",
    )
    parser.add_argument("--preview-count", type=int, default=1, help="Preview sample count before bulk run.")
    parser.add_argument("--skip-preview", action="store_true", help="Skip Piper preview generation.")
    parser.add_argument(
        "--audioset-revisions",
        default="6762f044d1c88619c7f2006486036192128fb07e,0049167e89f259a010c3f070fe3666d9e5242836,ceb9eaaa7844c9ad7351e659c84a572e376ad06d,main",
        help="Candidate AudioSet revisions for dataset download.",
    )
    parser.add_argument(
        "--features-preview-output",
        default=None,
        help="Optional path for a single augmented preview WAV.",
    )
    parser.add_argument(
        "--config-output",
        default=None,
        help="Override location for training_parameters.yaml (defaults to workspace).",
    )
    parser.add_argument(
        "--training-config",
        default=None,
        help="Config file path passed to train.py (defaults to --config-output or workspace default).",
    )
    parser.add_argument(
        "--similar-phrases-file",
        help="Optional text file of similar-phoneme phrases (one per line).",
    )
    parser.add_argument(
        "--similar-phrase",
        dest="similar_phrases",
        action="append",
        default=[],
        help="Inline phrase to use for the similar-phoneme dataset (repeatable).",
    )
    parser.add_argument(
        "--similar-samples-per-phrase",
        type=int,
        default=40,
        help="Samples generated per phrase in the similar-phoneme dataset.",
    )
    parser.add_argument(
        "--similar-batch-size",
        type=int,
        default=20,
        help="Batch size for the similar-phoneme Piper runs.",
    )
    parser.add_argument(
        "--similar-length-scales",
        default="0.9,1.0,1.1",
        help="Length scale overrides for similar-phoneme synthesis.",
    )
    parser.add_argument(
        "--similar-skip-existing",
        action="store_true",
        help="Skip similar-phoneme phrases that already have enough samples on disk.",
    )
    parser.add_argument("--skip-cpu-fallback", action="store_true", help="Forwarded to train.py.")
    parser.add_argument("--skip-setup", action="store_true", help="Skip the setup stage.")
    parser.add_argument("--skip-downloads", action="store_true", help="Skip dataset downloads.")
    parser.add_argument("--skip-samples", action="store_true", help="Skip synthetic sample generation.")
    parser.add_argument("--skip-similar-phrases", action="store_true", help="Skip similar-phoneme generation.")
    parser.add_argument("--skip-features", action="store_true", help="Skip spectrogram generation.")
    parser.add_argument("--skip-config", action="store_true", help="Skip YAML generation.")
    parser.add_argument("--skip-training", action="store_true", help="Skip the training run.")
    return parser.parse_args()


def run_step(script: str, base_args: list[str], extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPT_DIR / script), *base_args]
    if extra_args:
        cmd.extend(extra_args)
    print("→", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    base_args = [
        "--wake-word",
        cfg.wake_word,
        "--probability-cutoff",
        str(cfg.probability_cutoff),
        "--workspace",
        str(cfg.workspace),
        "--repo-path",
        str(cfg.repo_path),
    ]

    if not args.skip_setup:
        run_step("setup.py", base_args)

    if not args.skip_downloads:
        dataset_extra = ["--audioset-revisions", args.audioset_revisions]
        run_step("download_datasets.py", base_args, dataset_extra)

    if not args.skip_samples:
        sample_extra = [
            "--max-samples",
            str(args.max_samples),
            "--batch-size",
            str(args.batch_size),
            "--length-scales",
            args.length_scales,
            "--preview-count",
            str(args.preview_count),
        ]
        if args.skip_preview:
            sample_extra.append("--skip-preview")
        run_step("generate_samples.py", base_args, sample_extra)

    if not args.skip_similar_phrases:
        similar_flags: list[str] = []
        if args.similar_phrases_file:
            similar_flags.extend(["--phrases-file", args.similar_phrases_file])
        for phrase in args.similar_phrases:
            similar_flags.extend(["--phrase", phrase])
        if similar_flags:
            similar_flags.extend(
                [
                    "--samples-per-phrase",
                    str(args.similar_samples_per_phrase),
                    "--batch-size",
                    str(args.similar_batch_size),
                    "--length-scales",
                    args.similar_length_scales,
                ]
            )
            if args.similar_skip_existing:
                similar_flags.append("--skip-existing")
            run_step("generate_similar_phonemes.py", base_args, similar_flags)
        else:
            print("ℹ️ No similar-phoneme phrases supplied; skipping this stage.")

    if not args.skip_features:
        feature_extra: list[str] = []
        if args.features_preview_output:
            feature_extra.extend(["--preview-output", args.features_preview_output])
        run_step("generate_features.py", base_args, feature_extra)

    config_output = args.config_output or str(cfg.training_config_path)
    training_config = args.training_config or config_output

    if not args.skip_config:
        config_extra = ["--output", config_output]
        run_step("write_config.py", base_args, config_extra)

    if not args.skip_training:
        train_extra = ["--training-config", training_config]
        if args.skip_cpu_fallback:
            train_extra.append("--skip-cpu-fallback")
        run_step("train.py", base_args, train_extra)


if __name__ == "__main__":
    main()