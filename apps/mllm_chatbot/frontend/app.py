from __future__ import annotations

import json
import os
import time

import requests
import streamlit as st

st.set_page_config(
    page_title="Agri MLLM Chatbot",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("CHAT_API_URL", "http://127.0.0.1:8000/chat")
PDF_MAX_FILE_SIZE_BYTES = int(os.getenv("CHAT_PDF_MAX_FILE_SIZE_BYTES", str(5 * 1024 * 1024)))
# Connection timeout (s) + read timeout (s).
# Connect fast; allow up to 3 min for generation on slow hardware.
_TIMEOUT = (5, 180)

# ── Session state defaults ────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[dict[str, str]] = []
if "pending" not in st.session_state:
    st.session_state.pending = False   # True while waiting for a response
if "last_latency" not in st.session_state:
    st.session_state.last_latency: float | None = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌾 Agri MLLM")
    st.caption("Agriculture AI — text · image · PDF · audio")
    st.divider()

    st.markdown("**API endpoint**")
    st.code(API_URL, language=None)

    if st.session_state.last_latency is not None:
        st.caption(f"Last response: {st.session_state.last_latency:.1f}s")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_latency = None
        st.rerun()

# ── Render existing conversation ──────────────────────────────────────────────
for turn in st.session_state.history:
    role = turn.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(turn.get("content", ""))

# ── File uploaders (collapsed by default to reduce visual noise) ──────────────
with st.expander("📎 Attach files", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        image_file = st.file_uploader(
            "Image", type=["png", "jpg", "jpeg", "webp"], key="img_upload"
        )
    with col2:
        pdf_file = st.file_uploader("PDF", type=["pdf"], key="pdf_upload")
    with col3:
        audio_file = st.file_uploader(
            "Audio", type=["wav", "mp3", "flac", "m4a", "ogg"], key="audio_upload"
        )

# ── Chat input ────────────────────────────────────────────────────────────────
text = st.chat_input(
    "Ask an agriculture question…",
    disabled=st.session_state.pending,   # lock input while generating
)

if text and not st.session_state.pending:
    # Show user bubble immediately
    with st.chat_message("user"):
        st.markdown(text)
    st.session_state.history.append({"role": "user", "content": text})
    st.session_state.pending = True

    # Build request payload
    form_data = {
        "message": text,
        "history_json": json.dumps(st.session_state.history[-10:]),
    }
    files: dict[str, tuple] = {}
    if image_file is not None:
        files["image"] = (image_file.name, image_file.getvalue(), image_file.type or "application/octet-stream")
    if pdf_file is not None:
        pdf_bytes = pdf_file.getvalue()
        if len(pdf_bytes) > PDF_MAX_FILE_SIZE_BYTES:
            st.session_state.pending = False
            st.error(f"PDF is too large. Maximum allowed size is {PDF_MAX_FILE_SIZE_BYTES / (1024 * 1024):.1f} MB.")
            st.stop()
        files["pdf"] = (pdf_file.name, pdf_bytes, pdf_file.type or "application/pdf")
    if audio_file is not None:
        files["audio"] = (audio_file.name, audio_file.getvalue(), audio_file.type or "application/octet-stream")

    # Show assistant bubble with live status
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()

        start = time.monotonic()

        # Animated waiting indicator — updates every 0.5 s while the backend
        # processes, so the user always sees progress instead of a frozen page.
        with st.spinner("Generating response…"):
            try:
                response = requests.post(
                    API_URL,
                    data=form_data,
                    files=files,
                    timeout=_TIMEOUT,
                )
                response.raise_for_status()
                payload = response.json()

                elapsed = time.monotonic() - start
                st.session_state.last_latency = elapsed

                answer         = payload.get("answer", "")
                transcript     = payload.get("transcript")
                used_modalities = payload.get("used_modalities", [])

                # Clear spinner placeholder
                status_placeholder.empty()

                if transcript:
                    st.caption("🎙️ Audio transcript")
                    st.code(transcript)

                if used_modalities:
                    st.caption("Modalities used: " + ", ".join(f"`{m}`" for m in used_modalities))

                answer_placeholder.markdown(answer)
                st.caption(f"⏱ {elapsed:.1f}s")

                st.session_state.history.append({"role": "assistant", "content": answer})

            except requests.exceptions.ConnectTimeout:
                error_msg = "❌ Could not connect to backend — is it running?"
                answer_placeholder.error(error_msg)
                st.session_state.history.append({"role": "assistant", "content": error_msg})

            except requests.exceptions.ReadTimeout:
                error_msg = "⏱ Backend timed out — the model is taking too long. Try a shorter question or reduce MAX_NEW_TOKENS."
                answer_placeholder.error(error_msg)
                st.session_state.history.append({"role": "assistant", "content": error_msg})

            except requests.exceptions.HTTPError as exc:
                error_msg = f"❌ Backend error {exc.response.status_code}: {exc.response.text[:300]}"
                answer_placeholder.error(error_msg)
                st.session_state.history.append({"role": "assistant", "content": error_msg})

            except Exception as exc:  # noqa: BLE001
                error_msg = f"❌ Request failed: {exc}"
                answer_placeholder.error(error_msg)
                st.session_state.history.append({"role": "assistant", "content": error_msg})

    st.session_state.pending = False
    st.rerun()   # re-render to unlock input and update sidebar latency
