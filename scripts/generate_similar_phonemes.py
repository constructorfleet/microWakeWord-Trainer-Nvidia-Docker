#!/usr/bin/env python3
"""Generate negative samples made of similar-phoneme phrases via Piper TTS."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterable, TypedDict

from common import (
    TrainerConfig,
    add_common_args,
    comma_separated_list,
    pip_install,
    run_cmd,
)


class PhraseManifestEntry(TypedDict):
    phrase: str
    slug: str
    count: int


PIPER_REPO = "https://github.com/rhasspy/piper-sample-generator"
MODEL_NAME = "en_US-libritts_r-medium.pt"
MODEL_URL = (
    "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/" + MODEL_NAME
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a negative dataset of similar-sounding phrases for wake-word suppression."
    )
    add_common_args(parser)
    parser.add_argument(
        "--phrases-file",
        help="Text file containing one phrase per line (blank lines and # comments ignored).",
    )
    parser.add_argument(
        "--phrase",
        dest="phrases",
        action="append",
        default=[],
        help="Specify a phrase inline (can be repeated).",
    )
    parser.add_argument(
        "--samples-per-phrase",
        type=int,
        default=40,
        help="Number of augmented samples generated for each phrase (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Batch size passed to the Piper generator (default: %(default)s).",
    )
    parser.add_argument(
        "--length-scales",
        default="0.9,1.0,1.1",
        help="Comma-separated Piper length_scale values for speaking rate variation.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip phrases that already have at least samples-per-phrase WAVs on disk.",
    )
    parser.add_argument("--piper-url", default=PIPER_REPO, help="Repository containing generate_samples.py.")
    parser.add_argument("--piper-branch", default=None, help="Optional Piper branch to use.")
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
    deps: Iterable[str] = (
        "piper-tts>=1.2.0",
        "piper-phonemize-cross==1.2.1",
        "soundfile",
        "numpy",
        "onnxruntime-gpu>=1.16.0",
    )
    pip_install(deps)


def verify_onnx_provider() -> None:
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        print(f"ONNX Runtime providers: {providers}")
        if "CUDAExecutionProvider" not in providers:
            print(
                "⚠️ CUDAExecutionProvider not available. Piper will fall back to CPU; check GPU setup if expected."
            )
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"⚠️ Could not import onnxruntime to verify providers: {exc}")


def load_phrases(args: argparse.Namespace, cfg: TrainerConfig) -> list[str]:
    phrases: list[str] = []
    if args.phrases_file:
        file_path = Path(args.phrases_file)
        if not file_path.exists():
            raise FileNotFoundError(f"phrases file {file_path} does not exist")
        with open(file_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                phrases.append(line)
    phrases.extend(filter(None, (phrase.strip() for phrase in args.phrases)))

    deduped: list[str] = []
    seen = set()
    for phrase in phrases:
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(phrase)
    if not deduped:
        print("ℹ️ No phrases provided; skipping similar-phoneme generation.")
    return deduped


def slugify(text: str) -> str:
    import re

    slug = re.sub(r"[^a-z0-9]+", "_", text.lower())
    slug = slug.strip("_")
    return slug or "phrase"


def existing_phrase_count(output_dir: Path, slug: str) -> int:
    return len(list(output_dir.glob(f"{slug}_*.wav")))


def move_phrase_outputs(tmp_dir: Path, final_dir: Path, slug: str, start_index: int) -> int:
    count = 0
    for offset, wav in enumerate(sorted(tmp_dir.glob("*.wav"))):
        target = final_dir / f"{slug}_{start_index + offset:05d}.wav"
        wav.rename(target)
        count += 1
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return count


def main() -> None:
    args = parse_args()
    cfg = TrainerConfig.from_args(args)
    cfg.ensure_workspace()

    phrases = load_phrases(args, cfg)
    if not phrases:
        return

    cfg.similar_phonemes_dir.mkdir(parents=True, exist_ok=True)

    safe_clone(args.piper_url, cfg.piper_repo, branch=args.piper_branch)
    install_dependencies()
    verify_onnx_provider()
    model_path = ensure_model(cfg.piper_repo / "models")

    length_scales = comma_separated_list(args.length_scales)

    manifest: list[PhraseManifestEntry] = []

    for phrase in phrases:
        slug = slugify(phrase)
        existing = existing_phrase_count(cfg.similar_phonemes_dir, slug)
        if args.skip_existing and existing >= args.samples_per_phrase:
            print(f"ℹ️ {phrase!r} already has {existing} samples; skipping.")
            continue

        tmp_dir = cfg.similar_phonemes_dir / f".tmp_{slug}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(cfg.piper_repo / "generate_samples.py"),
            phrase,
            "--model",
            str(model_path),
            "--max-samples",
            str(args.samples_per_phrase),
            "--batch-size",
            str(args.batch_size),
            "--output-dir",
            str(tmp_dir),
        ]
        if length_scales:
            cmd += ["--length-scales", *length_scales]

        run_cmd(cmd)

        added = move_phrase_outputs(tmp_dir, cfg.similar_phonemes_dir, slug, existing)
        manifest.append({"phrase": phrase, "slug": slug, "count": added})
        print(f"✅ Added {added} samples for phrase '{phrase}'")

    manifest_dir = cfg.workspace / "dataset_manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifest_path = manifest_dir / "similar_phonemes.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"📄 Similar-phoneme manifest written to {manifest_path}")


if __name__ == "__main__":
    main()