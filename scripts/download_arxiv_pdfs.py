from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a small PDF corpus from arXiv and write metadata.")
    parser.add_argument("--queries", default="plant disease crop agriculture leaf")
    parser.add_argument("--max-pdfs", type=int, default=24)
    parser.add_argument("--output-dir", default="data/raw/papers")
    parser.add_argument("--metadata-jsonl", default=None)
    parser.add_argument("--per-query", type=int, default=20)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(" ", "_")


def fetch_feed(query: str, per_query: int) -> list[dict[str, str]]:
    search_query = " OR ".join(f"all:{term}" for term in query.split())
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({
            "search_query": search_query,
            "start": 0,
            "max_results": per_query,
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        root = ET.fromstring(response.read())

    entries: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        title = (entry.findtext("atom:title", default="", namespaces=ARXIV_NS) or "").strip().replace("\n", " ")
        summary = (entry.findtext("atom:summary", default="", namespaces=ARXIV_NS) or "").strip().replace("\n", " ")
        arxiv_id = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS) or "").rstrip("/").split("/")[-1]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        entries.append({"id": arxiv_id, "title": title, "summary": summary, "pdf_url": pdf_url})
    return entries


def download_pdf(pdf_url: str, destination: Path) -> None:
    with urllib.request.urlopen(pdf_url, timeout=120) as response:
        destination.write_bytes(response.read())


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(args.metadata_jsonl) if args.metadata_jsonl else output_dir.parent.parent / "annotations" / "paper_metadata.jsonl"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    records: list[dict[str, str]] = []

    for query in [value.strip() for value in args.queries.split(",") if value.strip()]:
        for item in fetch_feed(query, args.per_query):
            if item["id"] in seen_ids:
                continue
            seen_ids.add(item["id"])
            records.append(item)
            if len(records) >= args.max_pdfs:
                break
        if len(records) >= args.max_pdfs:
            break
        time.sleep(args.sleep_seconds)

    if not records:
        raise ValueError("No arXiv PDFs were discovered for the requested queries.")

    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        for item in records:
            pdf_name = sanitize_name(item["id"])
            pdf_path = output_dir / f"{pdf_name}.pdf"
            download_pdf(item["pdf_url"], pdf_path)

            record = {
                "id": pdf_name,
                "paper_id": pdf_name,
                "source_id": item["id"],
                "title": item["title"],
                "summary": item["summary"],
                "pdf_url": item["pdf_url"],
                "input_path": str(pdf_path),
                "query": args.queries,
            }
            metadata_file.write(json.dumps(record) + "\n")

    print(f"Downloaded {len(records)} PDF files to {output_dir}")
    print(f"Wrote paper metadata to {metadata_path}")


if __name__ == "__main__":
    main()
