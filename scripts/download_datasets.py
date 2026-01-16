#!/usr/bin/env python3
"""Download and preprocess the datasets used by microWakeWord training."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Sequence, TypedDict

import librosa
import numpy as np
import requests
import soundfile as sf
import scipy.io.wavfile

from datasets import load_dataset
from tqdm import tqdm

from common import TrainerConfig, add_common_args


class AudioDict(TypedDict, total=False):
    array: list[float]
    sampling_rate: int
    path: str


class DatasetRow(TypedDict, total=False):
    audio: AudioDict
    file: AudioDict
    path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and normalize background datasets.")
    add_common_args(parser)
    parser.add_argument(
        "--audioset-revisions",
        default="6762f044d1c88619c7f2006486036192128fb07e,0049167e89f259a010c3f070fe3666d9e5242836,ceb9eaaa7844c9ad7351e659c84a572e376ad06d,main",
        help="Candidate AudioSet revisions (comma-separated) to probe for FLAC archives.",
    )
    return parser.parse_args()


def sh(cmd: str) -> int:
    return subprocess.call(cmd, shell=True)


def curl(url: str, out: Path) -> int:
    return subprocess.call(f"curl -L -s --fail '{url}' -o '{out}'", shell=True)


def write_wav(dst: Path, data: np.ndarray, sr: int) -> None:
    clipped = np.clip(data, -1.0, 1.0)
    scipy.io.wavfile.write(dst, sr, (clipped * 32767).astype(np.int16))


def prepare_mit_rir(workspace: Path) -> None:
    rir_out = workspace / "mit_rirs"
    rir_out.mkdir(exist_ok=True)
    if any(rir_out.rglob("*.wav")):
        print("✅ mit_rirs exists; skipping.")
        return

    try:
        print("⬇️ MIT RIR (streaming + manual decode)…")
        ds = load_dataset(
            "davidscripka/MIT_environmental_impulse_responses",
            split="train",
            streaming=True,
        )
        ok = 0
        for i, row in enumerate(tqdm(ds, desc="MIT RIR")):
            try:
                audio_path = row["audio"]["path"]
                y, sr = librosa.load(audio_path, sr=16000, mono=True)
                write_wav(rir_out / f"rir_{i:04d}.wav", y, 16000)
                ok += 1
            except Exception:
                continue
        print(f"✅ MIT RIR saved: {ok} files")
        return
    except Exception as exc:
        print(f"⚠️ MIT RIR download failed: {exc}")

    try:
        print("⬇️ MIT RIR (fallback ZIP)…")
        zip_url = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
        zip_path = rir_out.parent / "MIT_RIR_Audio.zip"
        if not zip_path.exists():
            os.system(f"wget -q -O '{zip_path}' '{zip_url}'")
        os.system(f'unzip -q -o "{zip_path}" -d "{rir_out}"')
        for p in tqdm(list(rir_out.rglob("*.wav")), desc="Normalize MIT RIR"):
            audio, sr = sf.read(p, always_2d=False)
            if audio.ndim > 1:
                audio = audio[:, 0]
            if sr != 16000:
                audio, _ = librosa.load(p, sr=16000, mono=True)
            write_wav(p, audio, 16000)
        print("✅ MIT RIR fallback complete")
    except Exception as exc:
        print(f"❌ MIT RIR fallback failed: {exc}")


def prepare_audioset(workspace: Path, args: argparse.Namespace) -> None:
    audioset_dir = workspace / "audioset"
    audioset_dir.mkdir(exist_ok=True)
    audioset_out = workspace / "audioset_16k"
    audioset_out.mkdir(exist_ok=True)
    if any(audioset_out.rglob("*.wav")):
        print("✅ audioset_16k exists; skipping.")
        return

    rev_candidates = [rev.strip() for rev in args.audioset_revisions.split(",") if rev.strip()]
    tar_patterns = [
        "data/bal_train0{idx}.tar",
        "data/bal_train/bal_train0{idx}.tar",
    ]

    def find_working_rev() -> tuple[str | None, str | None]:
        for rev in rev_candidates:
            for pat in tar_patterns:
                probe = f"https://huggingface.co/datasets/agkphysics/AudioSet/resolve/{rev}/{pat.format(idx=0)}"
                if sh(f"curl -I -L --fail -s '{probe}' > /dev/null") == 0:
                    return rev, pat
        return None, None

    rev, pattern = find_working_rev()
    if rev is None or pattern is None:
        raise RuntimeError("Could not locate an AudioSet revision with FLAC tarballs present.")

    print(f"📌 Using AudioSet revision: {rev}")
    print(f"🗂️ Tar layout pattern: {pattern}")

    for i in range(10):
        rel = pattern.format(idx=i)
        url = f"https://huggingface.co/datasets/agkphysics/AudioSet/resolve/{rev}/{rel}"
        fname = rel.split("/")[-1]
        out_tar = audioset_dir / fname
        if out_tar.exists():
            continue
        print(f"⬇️ {fname}")
        if curl(url, out_tar) != 0:
            print(f"⚠️ Could not fetch {fname} at rev {rev}; continuing.")
            continue
        print(f"📦 Extract {fname}")
        if sh(f"tar -xf '{out_tar}' -C '{audioset_dir}'") != 0:
            print(f"⚠️ tar extract failed for {fname}; continuing.")

    flacs = list(audioset_dir.rglob("*.flac"))
    print(f"🔎 FLAC files: {len(flacs)}")
    audioset_bad: list[str] = []
    ok = 0
    for p in tqdm(flacs, desc="AudioSet→WAV (resample 16k mono)"):
        try:
            y, _ = librosa.load(p, sr=16000, mono=True)
            if y.size == 0:
                raise ValueError("empty audio")
            write_wav(audioset_out / (p.stem + ".wav"), y, 16000)
            ok += 1
        except Exception as exc:
            audioset_bad.append(f"{p}:{exc}")

    if audioset_bad:
        (audioset_out / "audioset_corrupted_files.log").write_text("\n".join(audioset_bad))
    print(f"✅ AudioSet complete ({ok} ok, {len(audioset_bad)} failed)")


def prepare_fma(workspace: Path) -> None:
    fma_zip_dir = workspace / "fma"
    fma_zip_dir.mkdir(exist_ok=True)
    fma_out = workspace / "fma_16k"
    fma_out.mkdir(exist_ok=True)

    zipname = "fma_xs.zip"
    zipurl = f"https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/{zipname}"
    zipout = fma_zip_dir / zipname
    if not zipout.exists():
        os.system(f"wget -q -O '{zipout}' '{zipurl}'")
        os.system(f"cd '{fma_zip_dir}' && unzip -q '{zipname}'")

    mp3s = list((fma_zip_dir / "fma_small").rglob("*.mp3"))
    print(f"🎵 FMA mp3 count: {len(mp3s)}")
    corrupt: list[str] = []
    for p in tqdm(mp3s, desc="FMA→16k WAV"):
        try:
            y, sr = librosa.load(p, sr=16000, mono=True)
            if y.size == 0:
                raise ValueError("empty audio")
            write_wav(fma_out / (p.stem + ".wav"), y, 16000)
        except Exception as exc:
            corrupt.append(f"{p}:{exc}")
    if corrupt:
        (workspace / "fma_corrupted_files.log").write_text("\n".join(corrupt))
    print("✅ FMA dataset ready")


def resample_and_normalize(
    samples: np.ndarray | Sequence[float] | None,
    sr: int,
) -> np.ndarray | None:
    if samples is None:
        return None
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    if not np.any(arr):
        return None
    peak = np.max(np.abs(arr))
    if peak > 1.0:
        arr = arr / peak
    return arr


def extract_audio(row: DatasetRow) -> tuple[np.ndarray | Sequence[float] | None, int | None]:
    audio = row.get("audio") or row.get("file")
    if isinstance(audio, dict) and "array" in audio:
        return audio["array"], audio.get("sampling_rate", 16000)
    path_hint = None
    if isinstance(audio, dict):
        path_hint = audio.get("path")
    path_hint = path_hint or row.get("path")
    if path_hint is None:
        return None, None
    data, sr = librosa.load(path_hint, sr=None, mono=True)
    return data, sr


def prepare_musan_and_fsd50k(workspace: Path) -> None:
    musan_plan = {
        "noise": {"subset": "noise", "split": "train", "limit": 1500},
        "speech": {"subset": "speech", "split": "train", "limit": 1500},
    }

    musan_root = workspace / "musan_16k"
    musan_root.mkdir(exist_ok=True)
    for tag, cfg in musan_plan.items():
        out_dir = musan_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(out_dir.glob("*.wav")))
        if existing >= cfg["limit"]:
            print(f"  • {tag}: {existing} clips ready; skipping")
            continue
        try:
            stream = load_dataset("speechcolab/musan", cfg["subset"], split=cfg.get("split", "train"), streaming=True)
        except Exception as exc:
            print(f"  • {tag}: unable to load ({exc})")
            continue
        collected = 0
        for row in tqdm(stream, total=cfg["limit"], desc=f"MUSAN {tag}"):
            if existing + collected >= cfg["limit"]:
                break
            samples, sr = extract_audio(row)
            clip = resample_and_normalize(samples, sr if sr else 16000)
            if clip is None:
                continue
            idx = existing + collected
            write_wav(out_dir / f"{tag}_{idx:05d}.wav", clip, 16000)
            collected += 1
        print(f"  • {tag}: {existing + collected} / {cfg['limit']} clips prepared")

    fsd_dir = workspace / "fsd50k_16k"
    fsd_dir.mkdir(exist_ok=True)
    if any(fsd_dir.glob("*.wav")):
        print("✅ fsd50k_16k exists; skipping full download.")
    else:
        fsd_splits = ["train", "validation", "test"]
        total_added = 0
        for split in fsd_splits:
            try:
                stream = load_dataset("Fhrozen/FSD50K", split=split, streaming=True)
            except Exception as exc:
                print(f"⚠️ Unable to stream FSD50K {split}: {exc}")
                continue
            split_added = 0
            for idx, row in enumerate(tqdm(stream, desc=f"FSD50K {split}", total=None)):
                samples, sr = extract_audio(row)
                clip = resample_and_normalize(samples, sr if sr else 16000)
                if clip is None:
                    continue
                write_wav(fsd_dir / f"{split}_{idx:06d}.wav", clip, 16000)
                split_added += 1
            total_added += split_added
            print(f"  • {split}: {split_added} clips prepared")
        print(f"✅ FSD50K complete ({total_added} clips across splits)")

    summary_path = workspace / "dataset_manifests" / "musan_fsd50k.json"
    summary_path.parent.mkdir(exist_ok=True)
    manifest = {
        "musan": {tag: len(list((musan_root / tag).glob("*.wav"))) for tag in musan_plan},
        "fsd50k": len(list(fsd_dir.glob("*.wav"))),
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"📄 Dataset manifest saved to {summary_path}")


def download_negative_archives(workspace: Path) -> None:
    output_dir = workspace / "negative_datasets"
    output_dir.mkdir(exist_ok=True)
    link_root = "https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/"
    filenames = ["dinner_party.zip", "dinner_party_eval.zip", "no_speech.zip", "speech.zip"]

    for fname in filenames:
        link = link_root + fname
        zip_path = output_dir / fname
        if not zip_path.exists():
            try:
                response = requests.get(link, stream=True)
                total_size = int(response.headers.get("content-length", 0))
                with open(zip_path, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        handle.write(chunk)
                print(f"Downloaded: {zip_path}")
            except Exception as exc:
                print(f"Error downloading {fname}: {exc}")
                continue
        try:
            import zipfile

            with zipfile.ZipFile(zip_path, "r") as archive:
                archive.extractall(output_dir)
            print(f"Extracted: {zip_path} to {output_dir}")
        except Exception as exc:
            print(f"Error extracting {fname}: {exc}")


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    prepare_mit_rir(cfg.workspace)
    prepare_audioset(cfg.workspace, args)
    prepare_fma(cfg.workspace)
    prepare_musan_and_fsd50k(cfg.workspace)
    download_negative_archives(cfg.workspace)


if __name__ == "__main__":
    main()