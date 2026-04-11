from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import fitz
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract figures from PDFs and encode them into .pt feature tensors.")
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--figure-image-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--min-width", type=int, default=64)
    parser.add_argument("--min-height", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    figure_image_dir = Path(args.figure_image_dir)
    feature_dir = Path(args.feature_dir)
    figure_image_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(args.metadata_path) if args.metadata_path else feature_dir / "pdf_figure_features.jsonl"
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    pdf_paths = sorted(pdf_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise ValueError(f"No PDFs found under {pdf_dir}")

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for pdf_path in pdf_paths:
            document = fitz.open(pdf_path)
            for page_index in range(len(document)):
                page = document.load_page(page_index)
                for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                    xref = image_info[0]
                    base_image = document.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image.get("ext", "png")

                    image = Image.open(BytesIO(image_bytes)).convert("RGB")
                    if image.width < args.min_width or image.height < args.min_height:
                        continue

                    stem = f"{pdf_path.stem}_page{page_index + 1:03d}_figure{image_index:03d}"
                    figure_image_path = figure_image_dir / f"{stem}.{image_ext}"
                    image.save(figure_image_path)

                    inputs = processor(images=image, return_tensors="pt")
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

                    feature_path = feature_dir / f"{stem}.pt"
                    torch.save(features.detach().cpu(), feature_path)

                    record = {
                        "id": stem,
                        "pdf_path": str(pdf_path),
                        "page_index": page_index,
                        "figure_index": image_index,
                        "figure_image_path": str(figure_image_path),
                        "feature_path": str(feature_path),
                        "feature_dim": int(features.shape[-1]),
                        "model_name": args.model_name,
                    }
                    metadata_file.write(json.dumps(record) + "\n")

            document.close()


if __name__ == "__main__":
    main()
