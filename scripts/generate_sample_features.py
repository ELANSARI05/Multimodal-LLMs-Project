from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate small sample .pt feature tensors for adapter training.")
    parser.add_argument("--output-dir", default="data/processed/features")
    parser.add_argument("--crop-image-dim", type=int, default=1024)
    parser.add_argument("--pdf-figure-dim", type=int, default=1024)
    parser.add_argument("--audio-dim", type=int, default=768)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(1, args.count + 1):
        crop = torch.randn(1, args.crop_image_dim)
        figure = torch.randn(4, args.pdf_figure_dim)
        audio = torch.randn(6, args.audio_dim)

        torch.save(crop, output_dir / f"crop_image_{idx:04d}.pt")
        torch.save(figure, output_dir / f"pdf_figure_{idx:04d}.pt")
        torch.save(audio, output_dir / f"audio_{idx:04d}.pt")

    print(f"Generated sample feature tensors in {output_dir}")


if __name__ == "__main__":
    main()
