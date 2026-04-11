from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModel, AutoProcessor

DATASET_REPO_ID = "mohanty/PlantVillage"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a real image-only training set from PlantVillage.")
    parser.add_argument("--output-root", default="data/plantvillage")
    parser.add_argument("--config-name", choices=["color", "grayscale", "segmented"], default="color")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def answer_from_crop_and_disease(crop: str, disease: str) -> str:
    clean_crop = crop.replace("_", " ")
    clean_disease = disease.replace("_", " ")
    if clean_disease.lower() == "healthy":
        return f"This {clean_crop} leaf appears healthy."
    return f"This {clean_crop} leaf is consistent with {clean_disease}."


def batched(items, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def parse_rel_path(rel_path: str) -> tuple[str, str]:
    label = Path(rel_path).parent.name
    if "___" in label:
        crop, disease = label.split("___", 1)
    else:
        crop, disease = "plant", label
    return crop, disease


def safe_sample_id(rel_path: str) -> str:
    path = Path(rel_path)
    label = path.parent.name.replace("/", "_").replace("\\", "_").replace(" ", "_")
    stem = path.stem.replace("/", "_").replace("\\", "_").replace(" ", "_")
    return f"{label}__{stem}"


def resolve_dataset_rows(split: str, config_name: str) -> list[str]:
    dataset = load_dataset(DATASET_REPO_ID, split=split)
    print(f"Loaded PlantVillage columns: {dataset.column_names}")

    rows: list[str] = []
    prefix = f"raw/{config_name}/"
    for item in dataset:
        if "image" in item and not isinstance(item["image"], str):
            raise ValueError(
                "The dataset now exposes a direct image column. This script currently expects path-like rows "
                "for PlantVillage and should be updated for the new schema."
            )

        rel_path = item.get("text") or item.get("image") or item.get("path")
        if not isinstance(rel_path, str):
            continue
        if rel_path.startswith(prefix):
            rows.append(rel_path)

    if not rows:
        raise ValueError(
            f"No PlantVillage rows matched config '{config_name}' in split '{split}'. "
            f"Available columns were: {dataset.column_names}"
        )
    return rows


def download_image(rel_path: str) -> str:
    return hf_hub_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        filename=rel_path,
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    feature_dir = output_root / "features"
    train_jsonl = output_root / "train.jsonl"
    annotations_jsonl = output_root / "annotations.jsonl"
    feature_dir.mkdir(parents=True, exist_ok=True)

    rel_paths = resolve_dataset_rows(args.split, args.config_name)
    if args.max_samples > 0:
        rel_paths = rel_paths[: min(args.max_samples, len(rel_paths))]

    print(f"Selected {len(rel_paths)} PlantVillage samples for config '{args.config_name}' and split '{args.split}'")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    with train_jsonl.open("w", encoding="utf-8") as train_file, annotations_jsonl.open("w", encoding="utf-8") as ann_file:
        for batch_rel_paths in batched(rel_paths, args.batch_size):
            local_paths: list[Path] = []
            images: list[Image.Image] = []

            for rel_path in batch_rel_paths:
                local_path = download_image(rel_path)
                local_paths.append(Path(local_path))
                images.append(Image.open(local_path).convert("RGB"))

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
            for rel_path, local_path, feature in zip(batch_rel_paths, local_paths, features, strict=True):
                crop, disease = parse_rel_path(rel_path)
                sample_id = safe_sample_id(rel_path)
                feature_path = feature_dir / f"{sample_id}.pt"
                torch.save(feature.unsqueeze(0), feature_path)

                prompt = f"What disease or health condition is shown in this {crop} leaf image?"
                answer = answer_from_crop_and_disease(crop, disease)

                train_record = {
                    "prompt": prompt,
                    "answer": answer,
                    "crop_image_feature_path": str(feature_path),
                }
                ann_record = {
                    "id": sample_id,
                    "source_rel_path": rel_path,
                    "downloaded_path": str(local_path),
                    "crop": crop,
                    "disease": disease,
                    "feature_path": str(feature_path),
                    "prompt": prompt,
                    "answer": answer,
                }
                train_file.write(json.dumps(train_record) + "\n")
                ann_file.write(json.dumps(ann_record) + "\n")

    print(f"Wrote PlantVillage training set to {output_root}")


if __name__ == "__main__":
    main()
