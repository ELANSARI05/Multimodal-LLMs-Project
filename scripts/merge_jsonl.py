from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge JSONL files into a single output file.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out_handle:
        for input_name in args.inputs:
            input_path = Path(input_name)
            if not input_path.exists():
                continue
            with input_path.open("r", encoding="utf-8") as in_handle:
                for line in in_handle:
                    line = line.strip()
                    if line:
                        out_handle.write(line + "\n")

    print(f"Merged JSONL files into {output_path}")


if __name__ == "__main__":
    main()
