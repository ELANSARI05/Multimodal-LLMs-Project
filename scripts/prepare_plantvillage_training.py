from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a real image-only training set from PlantVillage.")
    parser.add_argument("--output-root", default="data/plantvillage")
    parser.add_argument("--config-name", default="color")
    parser.add_argument("--split", default="train")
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


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    feature_dir = output_root / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = output_root / "train.jsonl"
    annotations_jsonl = output_root / "annotations.jsonl"

    dataset = load_dataset("mohanty/PlantVillage", args.config_name, split=args.split)
    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    rows = [dataset[idx] for idx in range(len(dataset))]
    with train_jsonl.open("w", encoding="utf-8") as train_file, annotations_jsonl.open("w", encoding="utf-8") as ann_file:
        for batch_rows in batched(rows, args.batch_size):
            images = [row["image"].convert("RGB") for row in batch_rows]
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
            for row, feature in zip(batch_rows, features, strict=True):
                sample_id = str(row.get("leaf_id") or row.get("label") or len(row))
                sample_id = sample_id.replace("/", "_").replace("\\", "_").replace(" ", "_")
                feature_path = feature_dir / f"{sample_id}.pt"
                torch.save(feature.unsqueeze(0), feature_path)

                prompt = f"What disease or health condition is shown in this {row['crop']} leaf image?"
                answer = answer_from_crop_and_disease(row["crop"], row["disease"])
                train_record = {
                    "prompt": prompt,
                    "answer": answer,
                    "crop_image_feature_path": str(feature_path),
                }
                ann_record = {
                    "id": sample_id,
                    "crop": row["crop"],
                    "disease": row["disease"],
                    "label": row["label"],
                    "leaf_id": row["leaf_id"],
                    "feature_path": str(feature_path),
                    "prompt": prompt,
                    "answer": answer,
                }
                train_file.write(json.dumps(train_record) + "\n")
                ann_file.write(json.dumps(ann_record) + "\n")

    print(f"Wrote PlantVillage training set to {output_root}")


if __name__ == "__main__":
    main()
