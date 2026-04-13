from __future__ import annotations

import re
from dataclasses import dataclass

import fitz


DEFAULT_PDF_MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
DEFAULT_PDF_TEXT_MAX_PAGES = 8
DEFAULT_PDF_TEXT_MAX_CHARS = 12_000
DEFAULT_PDF_TEXT_MAX_CHARS_PER_PAGE = 2_000


@dataclass(slots=True)
class PDFTextExtraction:
    text: str
    page_count: int
    pages_used: int
    truncated: bool
    source_size_bytes: int


def _normalize_page_text(text: str) -> str:
    text = text.replace("-\n", "")
    text = text.replace("\xa0", " ")

    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]

    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line)

    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs).strip()


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    if limit <= 0 or len(text) <= limit:
        return text, False

    truncated = text[:limit].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = text[:limit].strip()
    return truncated, True


def extract_pdf_text(
    pdf_bytes: bytes,
    *,
    max_file_size_bytes: int = DEFAULT_PDF_MAX_FILE_SIZE_BYTES,
    max_pages: int = DEFAULT_PDF_TEXT_MAX_PAGES,
    max_chars: int = DEFAULT_PDF_TEXT_MAX_CHARS,
    max_chars_per_page: int = DEFAULT_PDF_TEXT_MAX_CHARS_PER_PAGE,
) -> PDFTextExtraction:
    if max_file_size_bytes > 0 and len(pdf_bytes) > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        raise ValueError(f"PDF file is too large. Maximum allowed size is {max_mb:.1f} MB.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Could not read the uploaded PDF.") from exc

    pages_used = 0
    truncated = False
    parts: list[str] = []
    total_chars = 0

    try:
        page_count = len(document)
        page_limit = page_count if max_pages <= 0 else min(page_count, max_pages)
        if page_limit < page_count:
            truncated = True

        for page_idx in range(page_limit):
            page = document.load_page(page_idx)
            page_text = _normalize_page_text(page.get_text("text"))
            if not page_text:
                continue

            page_text, page_was_truncated = _truncate_text(page_text, max_chars_per_page)
            truncated = truncated or page_was_truncated

            page_header = f"[Page {page_idx + 1}]\n"
            remaining_chars = max_chars - total_chars
            if remaining_chars <= len(page_header):
                truncated = True
                break

            if len(page_text) + len(page_header) > remaining_chars:
                page_text, text_was_truncated = _truncate_text(page_text, remaining_chars - len(page_header))
                truncated = truncated or text_was_truncated

            if not page_text:
                truncated = True
                break

            parts.append(f"{page_header}{page_text}")
            total_chars += len(page_header) + len(page_text)
            pages_used += 1

            if total_chars >= max_chars:
                truncated = True
                break
    finally:
        document.close()

    return PDFTextExtraction(
        text="\n\n".join(parts).strip(),
        page_count=page_count,
        pages_used=pages_used,
        truncated=truncated,
        source_size_bytes=len(pdf_bytes),
    )
