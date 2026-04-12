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
    parser.add_argument("--papers-metadata-path", default=None)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--min-width", type=int, default=64)
    parser.add_argument("--min-height", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_paper_metadata(metadata_path: Path | None) -> dict[str, dict[str, str]]:
    if metadata_path is None or not metadata_path.exists():
        return {}

    records: dict[str, dict[str, str]] = {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            paper_id = str(record.get("id") or record.get("paper_id") or "")
            if paper_id:
                records[paper_id] = record
    return records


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

    raise TypeError(f"Unsupported PDF feature output type: {type(outputs)!r}")


def main() -> None:
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    figure_image_dir = Path(args.figure_image_dir)
    feature_dir = Path(args.feature_dir)
    figure_image_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(args.metadata_path) if args.metadata_path else feature_dir / "pdf_figure_features.jsonl"
    papers_metadata = load_paper_metadata(Path(args.papers_metadata_path) if args.papers_metadata_path else None)
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(args.device).eval()

    pdf_paths = sorted(pdf_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise ValueError(f"No PDFs found under {pdf_dir}")

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for pdf_path in pdf_paths:
            document = fitz.open(pdf_path)
            paper_id = pdf_path.stem
            paper_metadata = papers_metadata.get(paper_id, {})
            paper_title = (paper_metadata.get("title") or document.metadata.get("title") or pdf_path.stem).strip()
            paper_summary = (paper_metadata.get("summary") or document.metadata.get("subject") or "").strip()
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
                            raw_outputs = model.get_image_features(**inputs)
                        else:
                            raw_outputs = model(**inputs)

                        features = extract_feature_tensor(raw_outputs)

                    feature_path = feature_dir / f"{stem}.pt"
                    features_cpu = features.detach().cpu()
                    torch.save(features_cpu, feature_path)

                    prompt = f"What does the figure on page {page_index + 1} of the paper '{paper_title}' show?"
                    if paper_summary:
                        answer = paper_summary
                    else:
                        answer = f"This figure was extracted from the paper '{paper_title}'."

                    record = {
                        "id": stem,
                        "pdf_path": str(pdf_path),
                        "paper_title": paper_title,
                        "paper_summary": paper_summary,
                        "page_index": page_index,
                        "figure_index": image_index,
                        "figure_image_path": str(figure_image_path),
                        "feature_path": str(feature_path),
                        "pdf_figure_feature_path": str(feature_path),
                        "feature_dim": int(features_cpu.shape[-1]),
                        "prompt": prompt,
                        "answer": answer,
                        "model_name": args.model_name,
                    }
                    metadata_file.write(json.dumps(record) + "\n")

            document.close()


if __name__ == "__main__":
    main()
