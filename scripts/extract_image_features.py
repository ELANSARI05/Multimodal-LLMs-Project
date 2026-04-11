from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CLIP-style image features and save them as .pt tensors.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def list_images(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def batched(items: list[Path], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(args.metadata_path) if args.metadata_path else output_dir / "image_features.jsonl"
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    image_paths = list_images(input_dir)
    if not image_paths:
        raise ValueError(f"No images found under {input_dir}")

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for batch_paths in batched(image_paths, args.batch_size):
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}

            with torch.no_grad():
                if hasattr(model, "get_image_features"):
                    features = model.get_image_features(**inputs)
                else:
                    outputs = model(**inputs)
                    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        features = outputs.pooler_output
                    else:
                        features = outputs.last_hidden_state.mean(dim=1)

            features = features.detach().cpu()
            for image_path, feature in zip(batch_paths, features, strict=True):
                stem = image_path.stem
                feature_path = output_dir / f"{stem}.pt"
                torch.save(feature.unsqueeze(0), feature_path)

                record = {
                    "id": stem,
                    "input_path": str(image_path),
                    "feature_path": str(feature_path),
                    "feature_dim": feature.numel(),
                    "model_name": args.model_name,
                }
                metadata_file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
