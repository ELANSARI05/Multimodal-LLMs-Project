from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf
from datasets import load_dataset

YESNO_URL = "https://www.openslr.org/resources/1/waves_yesno.tar.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a speech dataset from Hugging Face and write WAV files plus annotations.")
    parser.add_argument("--dataset-name", default="google/fleurs")
    parser.add_argument("--dataset-config", default="en_us")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--output-dir", default="data/raw/audio")
    parser.add_argument("--annotations-jsonl", default=None)
    return parser.parse_args()


def safe_id(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(" ", "_")


def resolve_transcript(item: dict) -> str:
    return (
        item.get("transcription")
        or item.get("sentence")
        or item.get("text")
        or item.get("normalized_text")
        or ""
    )


def try_load_hf_dataset(args: argparse.Namespace, split_name: str):
    return load_dataset(args.dataset_name, args.dataset_config, split=split_name)


def build_yesno_fallback(output_dir: Path, max_samples: int) -> list[tuple[str, Path, str]]:
    cache_dir = output_dir.parent / ".web_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    archive_path = cache_dir / "waves_yesno.tar.gz"
    if not archive_path.exists():
        urllib.request.urlretrieve(YESNO_URL, archive_path)

    extracted_root = cache_dir / "yesno"
    dataset_dir = extracted_root / "waves_yesno"
    if not dataset_dir.exists():
        extracted_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(extracted_root)

    wav_paths = sorted(dataset_dir.glob("*.wav"))
    if max_samples > 0:
        wav_paths = wav_paths[: max_samples]

    records: list[tuple[str, Path, str]] = []
    for index, source_path in enumerate(wav_paths):
        audio_id = f"yesno_{index:06d}"
        target_path = output_dir / f"{audio_id}.wav"
        if not target_path.exists():
            shutil.copy2(source_path, target_path)

        transcript = " ".join("yes" if token == "1" else "no" for token in source_path.stem.split("_"))
        records.append((audio_id, target_path, transcript))

    return records


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    annotations_path = Path(args.annotations_jsonl) if args.annotations_jsonl else output_dir.parent.parent / "annotations" / "audio_annotations.jsonl"
    annotations_path.parent.mkdir(parents=True, exist_ok=True)

    split_name = args.split
    if args.max_samples > 0:
        split_name = f"{split_name}[:{args.max_samples}]"

    used_fallback = False
    try:
        dataset = try_load_hf_dataset(args, split_name)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" not in str(exc):
            raise
        dataset = None
        used_fallback = True

    with annotations_path.open("w", encoding="utf-8") as annotations_file:
        if dataset is not None:
            if len(dataset) == 0:
                raise ValueError(f"No samples were returned for {args.dataset_name}/{args.dataset_config} split {args.split}")

            for index, item in enumerate(dataset):
                audio = item["audio"]
                transcript = resolve_transcript(item)
                audio_id = safe_id(str(item.get("id") or f"{args.dataset_config}_{index:06d}"))
                audio_path = output_dir / f"{audio_id}.wav"

                waveform = audio["array"]
                sampling_rate = audio["sampling_rate"]
                sf.write(audio_path, waveform, sampling_rate)

                record = {
                    "id": audio_id,
                    "audio_id": audio_id,
                    "input_path": str(audio_path),
                    "prompt": "Transcribe the spoken audio.",
                    "answer": transcript,
                    "dataset_name": args.dataset_name,
                    "dataset_config": args.dataset_config,
                    "split": args.split,
                }
                annotations_file.write(json.dumps(record) + "\n")

            count = len(dataset)
        else:
            fallback_records = build_yesno_fallback(output_dir, args.max_samples)
            if not fallback_records:
                raise ValueError("Fallback audio dataset download succeeded but no samples were found.")

            for audio_id, audio_path, transcript in fallback_records:
                record = {
                    "id": audio_id,
                    "audio_id": audio_id,
                    "input_path": str(audio_path),
                    "prompt": "Transcribe the spoken audio.",
                    "answer": transcript,
                    "dataset_name": "openslr/yesno",
                    "dataset_config": "default",
                    "split": "train",
                }
                annotations_file.write(json.dumps(record) + "\n")

            count = len(fallback_records)

    if used_fallback:
        print("Dataset script loading is unsupported in this environment. Falling back to OpenSLR yes/no audio.")

    print(f"Downloaded {count} audio samples to {output_dir}")
    print(f"Wrote audio annotations to {annotations_path}")


if __name__ == "__main__":
    main()
