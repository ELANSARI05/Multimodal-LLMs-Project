from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build adapter-training JSONL from annotations and feature directories.")
    parser.add_argument("--annotations-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--crop-feature-dir", default=None)
    parser.add_argument("--pdf-feature-dir", default=None)
    parser.add_argument("--audio-feature-dir", default=None)
    parser.add_argument("--crop-id-field", default="crop_image_id")
    parser.add_argument("--pdf-id-field", default="pdf_figure_id")
    parser.add_argument("--audio-id-field", default="audio_id")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def ensure_pt_name(value: str) -> str:
    return value if value.endswith(".pt") else f"{value}.pt"


def maybe_resolve_feature(
    record: dict,
    explicit_key: str,
    id_key: str,
    feature_dir: str | None,
    strict: bool,
) -> str | None:
    if explicit_key in record and record[explicit_key]:
        return record[explicit_key]

    if feature_dir is None or id_key not in record or not record[id_key]:
        return None

    feature_path = Path(feature_dir) / ensure_pt_name(str(record[id_key]))
    if strict and not feature_path.exists():
        raise FileNotFoundError(f"Missing feature file: {feature_path}")
    return str(feature_path)


def main() -> None:
    args = parse_args()
    input_path = Path(args.annotations_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            out_record = {
                "prompt": record["prompt"],
                "answer": record["answer"],
            }

            crop_feature = maybe_resolve_feature(
                record, "crop_image_feature_path", args.crop_id_field, args.crop_feature_dir, args.strict
            )
            pdf_feature = maybe_resolve_feature(
                record, "pdf_figure_feature_path", args.pdf_id_field, args.pdf_feature_dir, args.strict
            )
            audio_feature = maybe_resolve_feature(
                record, "audio_feature_path", args.audio_id_field, args.audio_feature_dir, args.strict
            )

            if crop_feature:
                out_record["crop_image_feature_path"] = crop_feature
            if pdf_feature:
                out_record["pdf_figure_feature_path"] = pdf_feature
            if audio_feature:
                out_record["audio_feature_path"] = audio_feature

            dst.write(json.dumps(out_record) + "\n")


if __name__ == "__main__":
    main()
