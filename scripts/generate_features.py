#!/usr/bin/env python3
"""Create augmented spectrogram features for training and evaluation."""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import types

from pathlib import Path
from typing import Iterator, Optional, TYPE_CHECKING

import librosa
import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt
from mmap_ninja.ragged import RaggedMmap

from common import TrainerConfig, add_common_args

if TYPE_CHECKING:
    from microwakeword.audio.augmentation import Augmentation
    from microwakeword.audio.clips import Clips


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment audio clips and write ragged features.")
    add_common_args(parser)
    parser.add_argument(
        "--preview-output",
        default=None,
        help="Optional path to save a single augmented preview clip for sanity checks.",
    )
    return parser.parse_args()


def add_repo_to_path(cfg: TrainerConfig) -> None:
    candidates = [
        cfg.repo_path,
        cfg.repo_path / "microwakeword",
        Path("/data/microWakeWord"),
        Path("/data/microwakeword"),
        Path("./microwakeword").resolve(),
        Path("./microWakeWord").resolve(),
    ]
    for base in candidates:
        if base.is_dir():
            sys.path.insert(0, str(base))
    pkg_dir = cfg.repo_path / "microwakeword"
    if pkg_dir.is_dir():
        sys.path.insert(0, str(pkg_dir))


def validate_directories(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"❌ Missing required directories: {', '.join(missing)}")


def build_clips(
    cfg: TrainerConfig,
) -> tuple[
    "Clips",
    Optional["Clips"],
    Optional["Clips"],
    Optional["Clips"],
    "Augmentation",
    "Augmentation",
]:
    from microwakeword.audio.augmentation import Augmentation
    from microwakeword.audio.clips import Clips

    impulse_paths = [cfg.workspace / "mit_rirs"]
    background_paths = [
        cfg.workspace / "fma_16k",
        cfg.workspace / "audioset_16k",
        cfg.workspace / "musan_16k" / "noise",
        cfg.workspace / "musan_16k" / "speech",
    ]
    validate_directories(impulse_paths + background_paths)

    clips_tts = Clips(
        input_directory=str(cfg.generated_samples_dir),
        file_pattern="*.wav",
        max_clip_duration_s=5,
        remove_silence=True,
        random_split_seed=10,
        split_count=0.1,
    )

    clips_personal = None
    if cfg.personal_samples_dir.exists() and any(cfg.personal_samples_dir.glob("*.wav")):
        clips_personal = Clips(
            input_directory=str(cfg.personal_samples_dir),
            file_pattern="*.wav",
            max_clip_duration_s=5,
            remove_silence=True,
            random_split_seed=10,
            split_count=0.1,
        )
        print("✅ Found personal samples, will create separate feature set")

    clips_similar = None
    if cfg.similar_phonemes_dir.exists() and any(cfg.similar_phonemes_dir.glob("*.wav")):
        clips_similar = Clips(
            input_directory=str(cfg.similar_phonemes_dir),
            file_pattern="*.wav",
            max_clip_duration_s=5,
            remove_silence=False,
            random_split_seed=13,
            split_count=0.1,
        )
        print("✅ Found similar-phoneme samples, will create negative feature set")

    clips_fsd = None
    fsd_root = cfg.workspace / "fsd50k_16k"
    if fsd_root.exists() and any(fsd_root.glob("*.wav")):
        clips_fsd = Clips(
            input_directory=str(fsd_root),
            file_pattern="*.wav",
            max_clip_duration_s=5,
            remove_silence=False,
            random_split_seed=14,
            split_count=0.1,
        )
        print("✅ Found FSD50K negatives, will create feature set")

    augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.1,
            "TanhDistortion": 0.05,
            "PitchShift": 0.15,
            "BandStopFilter": 0.1,
            "AddColorNoise": 0.12,
            "AddBackgroundNoise": 0.85,
            "Gain": 0.8,
            "RIR": 0.7,
        },
        impulse_paths=[str(p) for p in impulse_paths],
        background_paths=[str(p) for p in background_paths],
        background_min_snr_db=-2,
        background_max_snr_db=8,
        min_jitter_s=0.1,
        max_jitter_s=0.35,
    )

    # Negative-only augmenter keeps spectral cues intact while bathing clips in
    # more realistic room noise to tamp down cough-triggered activations.
    neg_augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.05,
            "BandStopFilter": 0.15,
            "AddColorNoise": 0.2,
            "AddBackgroundNoise": 0.95,
            "Gain": 0.5,
            "RIR": 0.8,
        },
        impulse_paths=[str(p) for p in impulse_paths],
        background_paths=[str(p) for p in background_paths],
        background_min_snr_db=-5,
        background_max_snr_db=6,
        min_jitter_s=0.05,
        max_jitter_s=0.25,
    )

    return clips_tts, clips_personal, clips_similar, clips_fsd, augmenter, neg_augmenter


def audio_generator_from_wavs(source_dir: Path, split: str, repeat: int) -> Iterator[NDArray[np.float32]]:
    files = sorted(source_dir.glob("*.wav"))
    if not files:
        raise SystemExit(f"❌ No WAVs in {source_dir}. Generate samples first.")
    rng = random.Random(10)
    files_shuf = files[:]
    rng.shuffle(files_shuf)

    n = len(files_shuf)
    n_val = max(1, int(0.10 * n))
    n_test = max(1, int(0.10 * n))
    n_train = max(0, n - n_val - n_test)
    splits = {
        "train": files_shuf[:n_train],
        "validation": files_shuf[n_train : n_train + n_val],
        "test": files_shuf[n_train + n_val :],
    }
    file_list = splits.get(split, [])
    if not file_list:
        return
    for _ in range(max(1, int(repeat))):
        for path in file_list:
            y, _ = librosa.load(path, sr=16000, mono=True)
            yield y.astype(np.float32, copy=False)


def patch_clips(clips: "Clips", source_dir: Path) -> None:
    def generator(self, split="train", repeat=1):
        return audio_generator_from_wavs(source_dir, split, repeat)

    clips.audio_generator = types.MethodType(generator, clips)


def lowpass(signal: NDArray[np.float32], sr: int, cutoff: float = 1200.0) -> NDArray[np.float32]:
    nyq = sr * 0.5
    norm = min(0.99, cutoff / nyq)
    b, a = butter(4, norm, btype="low")
    return filtfilt(b, a, signal)


def ensure_muffled_variants(cfg: TrainerConfig) -> None:
    cfg.muffled_samples_dir.mkdir(exist_ok=True)
    created = 0
    for src in sorted(cfg.generated_samples_dir.glob("*.wav")):
        dest = cfg.muffled_samples_dir / f"{src.stem}_muffled.wav"
        if dest.exists():
            continue
        y, sr = librosa.load(src, sr=16000, mono=True)
        if not y.size:
            continue
        muffled = lowpass(y, sr) * 0.9
        sf_array = np.asarray(muffled, dtype=np.float32)
        import soundfile as snd

        snd.write(dest, sf_array, sr, subtype="PCM_16")
        created += 1
    if created:
        print(f"✅ Created {created} muffled wake word variants")
    else:
        print("ℹ️ Muffled wake word variants already exist; skipping generation")


def preview_augmented_clip(augmenter: "Augmentation", cfg: TrainerConfig, output_path: Path) -> None:
    import soundfile as snd

    candidates = list(cfg.generated_samples_dir.glob("*.wav"))
    if not candidates:
        print("⚠️ No generated samples available for preview.")
        return
    src_path = random.choice(candidates)
    y, sr = librosa.load(src_path, sr=16000, mono=True)
    try:
        y_aug = augmenter.augment_clip(y.astype(np.float32, copy=False))
    except Exception:
        y_aug = augmenter.augment_clip((y, sr))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snd.write(output_path, y_aug.astype(np.float32, copy=False), sr, subtype="PCM_16")
    print(f"Augmented clip saved to {output_path}")


def generate_feature_sets(
    cfg: TrainerConfig,
    clips_tts: "Clips",
    clips_personal: Optional["Clips"],
    clips_similar: Optional["Clips"],
    clips_fsd: Optional["Clips"],
    augmenter: "Augmentation",
    neg_augmenter: "Augmentation",
) -> None:
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    patch_clips(clips_tts, cfg.generated_samples_dir)
    if clips_personal is not None:
        patch_clips(clips_personal, cfg.personal_samples_dir)
    if clips_similar is not None:
        patch_clips(clips_similar, cfg.similar_phonemes_dir)
    if clips_fsd is not None:
        patch_clips(clips_fsd, cfg.workspace / "fsd50k_16k")

    ensure_muffled_variants(cfg)
    clips_muffled = None
    if any(cfg.muffled_samples_dir.glob("*.wav")):
        clips_muffled = Clips(
            input_directory=str(cfg.muffled_samples_dir),
            file_pattern="*.wav",
            max_clip_duration_s=5,
            remove_silence=True,
            random_split_seed=11,
            split_count=0.1,
        )
        patch_clips(clips_muffled, cfg.muffled_samples_dir)

    split_cfg = {
        "training": {"name": "train", "repetition": 2, "slide_frames": 10},
        "validation": {"name": "validation", "repetition": 1, "slide_frames": 10},
        "testing": {"name": "test", "repetition": 1, "slide_frames": 1},
    }
    neg_split_cfg = {
        "training": {"name": "train", "repetition": 2, "slide_frames": 1},
        "validation": {"name": "validation", "repetition": 1, "slide_frames": 1},
        "testing": {"name": "test", "repetition": 1, "slide_frames": 1},
    }

    cfg.augmented_features_dir.mkdir(exist_ok=True)
    for split, cfg_data in split_cfg.items():
        out_dir = cfg.augmented_features_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"🧪 Processing {split} (TTS) …")
        spectros = SpectrogramGeneration(
            clips=clips_tts,
            augmenter=augmenter,
            slide_frames=cfg_data["slide_frames"],
            step_ms=10,
        )
        RaggedMmap.from_generator(
            out_dir=str(out_dir / "wakeword_mmap"),
            sample_generator=spectros.spectrogram_generator(
                split=cfg_data["name"], repeat=cfg_data["repetition"]
            ),
            batch_size=100,
            verbose=True,
        )

    if clips_muffled is not None:
        cfg.augmented_muffled_dir.mkdir(exist_ok=True)
        for split, cfg_data in split_cfg.items():
            out_dir = cfg.augmented_muffled_dir / split
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"🧪 Processing {split} (muffled) …")
            spectros = SpectrogramGeneration(
                clips=clips_muffled,
                augmenter=augmenter,
                slide_frames=cfg_data["slide_frames"],
                step_ms=10,
            )
            RaggedMmap.from_generator(
                out_dir=str(out_dir / "wakeword_mmap"),
                sample_generator=spectros.spectrogram_generator(
                    split=cfg_data["name"], repeat=cfg_data["repetition"]
                ),
                batch_size=100,
                verbose=True,
            )

    if clips_personal is not None:
        cfg.personal_augmented_dir.mkdir(exist_ok=True)
        for split, cfg_data in split_cfg.items():
            out_dir = cfg.personal_augmented_dir / split
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"🧪 Processing {split} (personal) …")
            spectros = SpectrogramGeneration(
                clips=clips_personal,
                augmenter=augmenter,
                slide_frames=cfg_data["slide_frames"],
                step_ms=10,
            )
            RaggedMmap.from_generator(
                out_dir=str(out_dir / "wakeword_mmap"),
                sample_generator=spectros.spectrogram_generator(
                    split=cfg_data["name"], repeat=cfg_data["repetition"]
                ),
                batch_size=100,
                verbose=True,
            )

    if clips_fsd is not None:
        cfg.fsd50k_features_dir.mkdir(exist_ok=True)
        for split, cfg_data in neg_split_cfg.items():
            out_dir = cfg.fsd50k_features_dir / split
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"🧪 Processing {split} (FSD50K negatives) …")
            spectros = SpectrogramGeneration(
                clips=clips_fsd,
                augmenter=neg_augmenter,
                slide_frames=cfg_data["slide_frames"],
                step_ms=10,
            )
            RaggedMmap.from_generator(
                out_dir=str(out_dir / "negatives_mmap"),
                sample_generator=spectros.spectrogram_generator(
                    split=cfg_data["name"], repeat=cfg_data["repetition"]
                ),
                batch_size=100,
                verbose=True,
            )

    if clips_similar is not None:
        cfg.similar_phonemes_features_dir.mkdir(exist_ok=True)
        for split, cfg_data in neg_split_cfg.items():
            out_dir = cfg.similar_phonemes_features_dir / split
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"🧪 Processing {split} (similar-phoneme negatives) …")
            spectros = SpectrogramGeneration(
                clips=clips_similar,
                augmenter=augmenter,
                slide_frames=cfg_data["slide_frames"],
                step_ms=10,
            )
            RaggedMmap.from_generator(
                out_dir=str(out_dir / "negatives_mmap"),
                sample_generator=spectros.spectrogram_generator(
                    split=cfg_data["name"], repeat=cfg_data["repetition"]
                ),
                batch_size=100,
                verbose=True,
            )


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    add_repo_to_path(cfg)
    clips_tts, clips_personal, clips_similar, clips_fsd, augmenter, neg_augmenter = build_clips(cfg)

    if args.preview_output:
        preview_augmented_clip(augmenter, cfg, Path(args.preview_output))

    generate_feature_sets(
        cfg,
        clips_tts,
        clips_personal,
        clips_similar,
        clips_fsd,
        augmenter,
        neg_augmenter,
    )
    print("✅ Features ready")


if __name__ == "__main__":
    main()