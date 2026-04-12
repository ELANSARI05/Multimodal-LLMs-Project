from __future__ import annotations

import argparse
import json
import zipfile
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
    parser.add_argument("--config-name", choices=["default", "color", "grayscale", "segmented"], default="default")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-training", action="store_true")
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


def load_plantvillage_dataset(split: str, config_name: str):
    requested_configs = [config_name] if config_name != "default" else []
    requested_configs.append("default")

    for candidate in requested_configs:
        try:
            if candidate == "default":
                dataset = load_dataset(DATASET_REPO_ID, "default", split=split)
            else:
                dataset = load_dataset(DATASET_REPO_ID, candidate, split=split)
            if candidate != config_name:
                print(
                    f"Requested PlantVillage config '{config_name}' is unavailable; using '{candidate}' instead."
                )
            return dataset
        except ValueError as exc:
            if "BuilderConfig" not in str(exc):
                raise

    raise ValueError(f"Unable to load PlantVillage split '{split}' for config '{config_name}'.")


def ensure_plantvillage_data_root(cache_root: Path) -> Path:
    data_root = cache_root / "extracted"
    raw_dir = data_root / "raw"
    if raw_dir.exists():
        return data_root

    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = hf_hub_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        filename="data.zip",
    )

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(data_root)

    return data_root


def resolve_local_image_path(rel_path: str, data_root: Path) -> Path:
    candidate = data_root / rel_path
    if candidate.exists():
        return candidate

    if rel_path.startswith("raw/"):
        alt_candidate = data_root / rel_path.removeprefix("raw/")
        if alt_candidate.exists():
            return alt_candidate

    raise FileNotFoundError(f"Could not resolve PlantVillage image path '{rel_path}' under '{data_root}'.")


def resolve_crop_and_disease(item: dict, dataset) -> tuple[str, str]:
    crop = item.get("crop")
    disease = item.get("disease")

    if isinstance(crop, str) and isinstance(disease, str):
        return crop, disease

    label = item.get("label")
    if isinstance(label, str):
        crop, disease = parse_rel_path(label)
        return crop, disease

    label_feature = dataset.features.get("label")
    if label_feature is not None and hasattr(label_feature, "names"):
        label_names = getattr(label_feature, "names", None)
        if isinstance(label, int) and label_names and 0 <= label < len(label_names):
            crop, disease = parse_rel_path(label_names[label])
            return crop, disease

    path_like = item.get("path") or item.get("text")
    if isinstance(path_like, str):
        return parse_rel_path(path_like)

    return "plant", "unknown"


def resolve_image_source(item: dict, data_root: Path) -> Path | Image.Image | None:
    image_value = item.get("image")
    if isinstance(image_value, Image.Image):
        return image_value
    if isinstance(image_value, str):
        return resolve_local_image_path(image_value, data_root)

    for key in ("path", "text"):
        value = item.get(key)
        if isinstance(value, str):
            return resolve_local_image_path(value, data_root)

    return None


def resolve_dataset_samples(split: str, config_name: str, data_root: Path) -> list[dict[str, object]]:
    dataset = load_plantvillage_dataset(split, config_name)

    print(f"Loaded PlantVillage columns: {dataset.column_names}")

    samples: list[dict[str, object]] = []
    for index, item in enumerate(dataset):
        image_source = resolve_image_source(item, data_root)
        if image_source is None:
            continue

        crop, disease = resolve_crop_and_disease(item, dataset)
        leaf_id = item.get("leaf_id")
        sample_base = f"{crop}___{disease}" if disease else crop
        if leaf_id is not None:
            sample_id = f"{sample_base}__{str(leaf_id).replace('/', '_').replace('\\', '_').replace(' ', '_')}"
        else:
            sample_id = f"{sample_base}__{index:06d}"

        samples.append(
            {
                "id": sample_id,
                "image_source": image_source,
                "crop": crop,
                "disease": disease,
                "source_rel_path": item.get("image_path") or item.get("text") or item.get("path"),
            }
        )

    if not samples:
        raise ValueError(
            f"No PlantVillage rows could be resolved for config '{config_name}' in split '{split}'. "
            f"Available columns were: {dataset.column_names}"
        )

    return samples


def extract_feature_tensor(outputs) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs

    for attribute_name in ("image_embeds", "pooler_output"):
        value = getattr(outputs, attribute_name, None)
        if isinstance(value, torch.Tensor):
            return value

    last_hidden_state = getattr(outputs, "last_hidden_state", None)
    if isinstance(last_hidden_state, torch.Tensor):
        if last_hidden_state.dim() == 3:
            return last_hidden_state.mean(dim=1)
        return last_hidden_state

    if isinstance(outputs, dict):
        for key in ("image_embeds", "pooler_output", "last_hidden_state"):
            value = outputs.get(key)
            if isinstance(value, torch.Tensor):
                if key == "last_hidden_state" and value.dim() == 3:
                    return value.mean(dim=1)
                return value

    raise TypeError(f"Unsupported PlantVillage feature output type: {type(outputs)!r}")


def download_image(rel_path: str) -> str:
    return hf_hub_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        filename=rel_path,
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    data_root = ensure_plantvillage_data_root(output_root / ".source")
    feature_dir = output_root / "features"
    train_jsonl = output_root / "train.jsonl"
    annotations_jsonl = output_root / "annotations.jsonl"
    feature_dir.mkdir(parents=True, exist_ok=True)

    samples = resolve_dataset_samples(args.split, args.config_name, data_root)
    if args.max_samples > 0:
        samples = samples[: min(args.max_samples, len(samples))]

    print(f"Selected {len(samples)} PlantVillage samples for config '{args.config_name}' and split '{args.split}'")

    if args.skip_training:
        print(f"Wrote PlantVillage training set to {output_root}")
        return

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    with train_jsonl.open("w", encoding="utf-8") as train_file, annotations_jsonl.open("w", encoding="utf-8") as ann_file:
        for batch_samples in batched(samples, args.batch_size):
            local_paths: list[Path | None] = []
            images: list[Image.Image] = []

            for sample in batch_samples:
                image_source = sample["image_source"]
                if isinstance(image_source, Path):
                    local_paths.append(image_source)
                    with Image.open(image_source) as opened_image:
                        images.append(opened_image.convert("RGB"))
                elif isinstance(image_source, Image.Image):
                    local_paths.append(None)
                    images.append(image_source.convert("RGB"))
                else:
                    raise TypeError(f"Unsupported PlantVillage image source type: {type(image_source)!r}")

            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}

            with torch.no_grad():
                if hasattr(model, "get_image_features"):
                    raw_outputs = model.get_image_features(**inputs)
                else:
                    raw_outputs = model(**inputs)

                features = extract_feature_tensor(raw_outputs)

            features = features.detach().cpu()
            for sample, local_path, feature in zip(batch_samples, local_paths, features, strict=True):
                sample_id = sample["id"]
                feature_path = feature_dir / f"{sample_id}.pt"
                torch.save(feature.unsqueeze(0), feature_path)

                crop = sample["crop"]
                disease = sample["disease"]
                prompt = f"What disease or health condition is shown in this {crop} leaf image?"
                answer = answer_from_crop_and_disease(crop, disease)

                train_record = {
                    "prompt": prompt,
                    "answer": answer,
                    "crop_image_feature_path": str(feature_path),
                }
                ann_record = {
                    "id": sample_id,
                    "source_rel_path": sample["source_rel_path"],
                    "downloaded_path": str(local_path) if local_path is not None else None,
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
