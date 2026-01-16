#!/usr/bin/env python3
"""Generate the training_parameters.yaml file used by microwakeword.model_train_eval."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, TypedDict

import yaml

from common import TrainerConfig, add_common_args


class FeatureConfig(TypedDict):
    features_dir: str
    sampling_weight: float
    penalty_weight: float
    truth: bool
    truncation_strategy: Literal["truncate_start", "random", "split"]
    type: Literal["mmap"]


ConfigValue = str | float | int | None | list[int] | list[float] | list[FeatureConfig]
ConfigMap = dict[str, ConfigValue]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write training_parameters.yaml with current assets.")
    add_common_args(parser)
    parser.add_argument(
        "--output",
        default=None,
        help="Optional alternate path for the YAML file (defaults to workspace/training_parameters.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    config: ConfigMap = {
        "window_step_ms": 10,
        "train_dir": "trained_models/wakeword",
    }

    features: list[FeatureConfig] = [
        {
            "features_dir": "generated_augmented_features",
            "sampling_weight": 2.0,
            "penalty_weight": 1.0,
            "truth": True,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        }
    ]

    muffled_feature_dir = cfg.augmented_muffled_dir / "training" / "wakeword_mmap"
    if muffled_feature_dir.exists():
        features.append(
            {
                "features_dir": "generated_augmented_features_muffled",
                "sampling_weight": 1.4,
                "penalty_weight": 1.0,
                "truth": True,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    else:
        print("⚠️ Muffled feature set missing; skipping from config")

    core_negatives: list[FeatureConfig] = [
        {
            "features_dir": "negative_datasets/speech",
            "sampling_weight": 10.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": "negative_datasets/dinner_party",
            "sampling_weight": 10.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": "negative_datasets/no_speech",
            "sampling_weight": 6.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
    ]
    features.extend(core_negatives)

    fsd50k_feature_dir = cfg.fsd50k_features_dir / "training" / "negatives_mmap"
    if fsd50k_feature_dir.exists():
        features.append(
            {
                "features_dir": "fsd50k_features",
                "sampling_weight": 14.0,
                "penalty_weight": 1.4,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            }
        )
    else:
        print("⚠️ FSD50K feature set missing; skipping from config")

    similar_feature_dir = cfg.similar_phonemes_features_dir / "training" / "negatives_mmap"
    if similar_feature_dir.exists():
        features.append(
            {
                "features_dir": "similar_phonemes_features",
                "sampling_weight": 14.0,
                "penalty_weight": 1.4,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            }
        )
    else:
        print("⚠️ Similar-phoneme feature set missing; skipping from config")

    features.append(
        {
            "features_dir": "negative_datasets/dinner_party_eval",
            "sampling_weight": 0.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "split",
            "type": "mmap",
        }
    )

    if (cfg.personal_augmented_dir / "training").exists():
        personal_entry = {
            "features_dir": "personal_augmented_features",
            "sampling_weight": 3.0,
            "penalty_weight": 1.0,
            "truth": True,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        }
        insert_index = 2 if any(
            item.get("features_dir") == "generated_augmented_features_muffled" for item in features
        ) else 1
        features.insert(insert_index, personal_entry)
        print("✅ Added personal features with higher weight (3.0)")

    config["features"] = features
    config["training_steps"] = [45000]
    config["positive_class_weight"] = [1.0]
    config["negative_class_weight"] = [24.0]
    config["learning_rates"] = [0.0008]
    config["batch_size"] = 16
    config["time_mask_max_size"] = [0]
    config["time_mask_count"] = [0]
    config["freq_mask_max_size"] = [0]
    config["freq_mask_count"] = [0]
    config["eval_step_interval"] = 400
    config["clip_duration_ms"] = 1500
    config["target_minimization"] = 0.95
    config["minimization_metric"] = None
    config["maximization_metric"] = "average_viable_recall"

    output_path = Path(args.output) if args.output else cfg.training_config_path
    with open(output_path, "w", encoding="utf-8") as handle:
        yaml.dump(config, handle)

    print(f"✅ Wrote {output_path}")


if __name__ == "__main__":
    main()