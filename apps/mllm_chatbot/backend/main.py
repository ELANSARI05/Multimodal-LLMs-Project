from __future__ import annotations

import asyncio
import json
import os
from functools import partial
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from .inference import AgriChatEngine
from .pdf_text import DEFAULT_PDF_MAX_FILE_SIZE_BYTES


FRONTEND_HTML = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


PDF_MAX_FILE_SIZE_BYTES = _env_int("PDF_MAX_FILE_SIZE_BYTES", DEFAULT_PDF_MAX_FILE_SIZE_BYTES)
DEFAULT_ADAPTER_DIR = REPO_ROOT / "checkpoints"


def _parse_history(history_json: str | None) -> list[dict[str, str]]:
    if not history_json:
        return []
    try:
        value = json.loads(history_json)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        return []
    except json.JSONDecodeError:
        return []


app = FastAPI(title="Agri MLLM Chat API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# AgriChatEngine loads all models at startup (including eager warm-up of
# auxiliaries). This happens once — no loading penalty on any request.
engine = AgriChatEngine(
    model_name=os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct"),
    adapter_dir=os.getenv("ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR) if DEFAULT_ADAPTER_DIR.exists() else ""),
    device=os.getenv("DEVICE", "cuda"),
    max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "192")),
)

# Dedicated single-thread executor for inference.
# Using a 1-worker ThreadPoolExecutor (not asyncio's default pool) ensures
# that GPU/CPU-bound generation never competes with other workers for CUDA
# context — PyTorch is not thread-safe across multiple concurrent calls to
# the same model.  One request at a time is processed; others queue.
_inference_executor = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(max_workers=1)


@app.get("/", include_in_schema=False, response_model=None)
def home():
    if FRONTEND_HTML.exists():
        return FileResponse(str(FRONTEND_HTML), media_type="text/html")
    return HTMLResponse("<h3>Frontend file not found.</h3>", status_code=404)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "pdf_max_file_size_bytes": PDF_MAX_FILE_SIZE_BYTES,
        "adapter_dir": os.getenv("ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR) if DEFAULT_ADAPTER_DIR.exists() else ""),
    }


@app.post("/chat")
async def chat(
    message: Annotated[str, Form(...)],
    history_json: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None,
    pdf: Annotated[UploadFile | None, File()] = None,
    audio: Annotated[UploadFile | None, File()] = None,
) -> dict[str, object]:
    # Read uploads asynchronously (non-blocking I/O)
    image_bytes = await image.read() if image is not None else None
    pdf_bytes   = await pdf.read()   if pdf   is not None else None
    audio_bytes = await audio.read() if audio is not None else None
    audio_filename = (audio.filename if audio is not None and audio.filename else "audio.wav")

    if pdf_bytes is not None and len(pdf_bytes) > PDF_MAX_FILE_SIZE_BYTES:
        limit_mb = PDF_MAX_FILE_SIZE_BYTES / (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"PDF is too large. Maximum allowed size is {limit_mb:.1f} MB.")

    history = _parse_history(history_json)

    # engine.chat() is synchronous and CPU/GPU-bound.
    # Running it directly inside an async def would block FastAPI's event loop,
    # freezing all other pending requests for the entire generation duration.
    # We offload it to a dedicated ThreadPoolExecutor so the event loop stays
    # free to handle health checks, new connections, etc.
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            _inference_executor,
            partial(
                engine.chat,
                message=message,
                history=history,
                image_bytes=image_bytes,
                pdf_bytes=pdf_bytes,
                audio_bytes=audio_bytes,
                audio_filename=audio_filename,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "answer": result.answer,
        "transcript": result.transcript,
        "used_modalities": result.used_modalities,
    }
