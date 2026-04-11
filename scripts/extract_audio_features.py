from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import torch
from transformers import AutoModel, AutoProcessor

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract audio features and save them as .pt tensors.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--model-name", default="facebook/wav2vec2-base-960h")
    parser.add_argument("--pooling", choices=["mean", "sequence"], default="mean")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def list_audio(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(args.metadata_path) if args.metadata_path else output_dir / "audio_features.jsonl"
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    sampling_rate = processor.feature_extractor.sampling_rate
    audio_paths = list_audio(input_dir)
    if not audio_paths:
        raise ValueError(f"No audio files found under {input_dir}")

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for audio_path in audio_paths:
            waveform, _ = librosa.load(audio_path, sr=sampling_rate, mono=True)
            inputs = processor(waveform, sampling_rate=sampling_rate, return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                features = outputs.last_hidden_state.detach().cpu().squeeze(0)

            if args.pooling == "mean":
                features = features.mean(dim=0, keepdim=True)

            feature_path = output_dir / f"{audio_path.stem}.pt"
            torch.save(features, feature_path)

            record = {
                "id": audio_path.stem,
                "input_path": str(audio_path),
                "feature_path": str(feature_path),
                "feature_dim": int(features.shape[-1]),
                "sequence_length": int(features.shape[0]),
                "model_name": args.model_name,
                "pooling": args.pooling,
            }
            metadata_file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
