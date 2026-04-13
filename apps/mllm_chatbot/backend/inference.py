from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
import requests
import torch
import torch.nn as nn
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPModel,
    CLIPVisionModel,
)

from agri_mllm.modeling.architecture import AgricultureMultiInputModel
from agri_mllm.modeling.config import AgricultureModelConfig, ProjectorConfig
from .pdf_text import (
    DEFAULT_PDF_MAX_FILE_SIZE_BYTES,
    DEFAULT_PDF_TEXT_MAX_CHARS,
    DEFAULT_PDF_TEXT_MAX_PAGES,
    extract_pdf_text,
)


@dataclass
class ChatResult:
    answer: str
    transcript: str | None
    used_modalities: list[str]


class NotebookStylePatchProjector(nn.Module):
    def __init__(self, vit_dim: int, llm_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vit_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        return self.mlp(patch_tokens)


# ── Notebook system prompt (matches train_projector.py / inference.py exactly) ──
_AGRI_SYSTEM_PROMPT = (
    "You are an expert agriculture assistant. "
    "Give practical, concise, field-ready advice."
)

_DEFAULT_PDF_TEXT_MAX_TOKENS = 1200
_DEFAULT_VISUAL_MAX_NEW_TOKENS = 96


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


class AgriChatEngine:
    def __init__(
        self,
        model_name: str,
        adapter_dir: str | None,
        device: str,
        max_new_tokens: int,
    ) -> None:
        self._configure_hf_cache()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.vision_model_name = os.getenv("VISION_MODEL_NAME", "openai/clip-vit-base-patch32")
        self.pdf_max_file_size_bytes = _env_int("PDF_MAX_FILE_SIZE_BYTES", DEFAULT_PDF_MAX_FILE_SIZE_BYTES)
        self.pdf_text_max_pages = _env_int("PDF_TEXT_MAX_PAGES", DEFAULT_PDF_TEXT_MAX_PAGES)
        self.pdf_text_max_chars = _env_int("PDF_TEXT_MAX_CHARS", DEFAULT_PDF_TEXT_MAX_CHARS)
        self.pdf_text_max_tokens = _env_int("PDF_TEXT_MAX_TOKENS", _DEFAULT_PDF_TEXT_MAX_TOKENS)
        self.visual_max_new_tokens = _env_int(
            "VISUAL_MAX_NEW_TOKENS",
            min(max_new_tokens, _DEFAULT_VISUAL_MAX_NEW_TOKENS),
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.multimodal_model: AgricultureMultiInputModel | None = None
        self.text_model: nn.Module | None = None
        self.notebook_visual_mode: bool = False

        self.nb_vit: CLIPVisionModel | None = None
        self.nb_vit_processor: CLIPImageProcessor | None = None
        self.nb_projector: NotebookStylePatchProjector | None = None
        self.nb_llm: nn.Module | None = None

        self.vision_processor: AutoProcessor | None = None
        self.vision_model: AutoModel | None = None
        self.clip_processor: AutoProcessor | None = None
        self.clip_model: CLIPModel | None = None

        if adapter_dir:
            adapter_path = self._resolve_adapter_path(adapter_dir)
            state_path = adapter_path / "adapter_state.pt"
            args_path = adapter_path / "training_args.json"
            peft_adapter_config = adapter_path / "adapter_config.json"
            peft_adapter_weights = adapter_path / "adapter_model.safetensors"
            visual_bundle = self._resolve_visual_bundle_paths(adapter_path)

            if state_path.exists() and args_path.exists():
                self.multimodal_model = self._load_multimodal_model(adapter_path, model_name)
                self.text_model = self.multimodal_model.llm
            elif visual_bundle is not None:
                projector_path, visual_lora_dir = visual_bundle
                self.multimodal_model = self._load_visual_bundle_model(
                    projector_path=projector_path,
                    visual_lora_dir=visual_lora_dir,
                    base_model_name=model_name,
                )
                if self.multimodal_model is None and self.notebook_visual_mode and self.nb_llm is not None:
                    self.text_model = self.nb_llm
                elif self.multimodal_model is not None:
                    self.text_model = self.multimodal_model.llm
            elif peft_adapter_config.exists() and peft_adapter_weights.exists():
                self.text_model = self._load_text_lora_model(adapter_path, model_name)

        if self.multimodal_model is None and self.text_model is None:
            self.text_model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()

    def _resolve_adapter_path(self, adapter_dir: str | os.PathLike[str]) -> Path:
        path = Path(adapter_dir)
        if path.is_absolute():
            return path

        if path.exists():
            return path.resolve()

        repo_root = Path(__file__).resolve().parents[3]
        return (repo_root / path).resolve()

    def _configure_hf_cache(self) -> None:
        if os.getenv("DISABLE_AUTO_HF_CACHE") == "1":
            return

        current_hf_home = os.getenv("HF_HOME", "")
        current_hub_cache = os.getenv("HUGGINGFACE_HUB_CACHE", "")
        current_transformers_cache = os.getenv("TRANSFORMERS_CACHE", "")

        default_windows_cache_hint = ".cache\\huggingface"
        points_to_default_c_cache = any(
            default_windows_cache_hint in value.replace("/", "\\").lower()
            for value in (current_hf_home, current_hub_cache, current_transformers_cache)
            if value
        )

        if (current_hf_home or current_hub_cache or current_transformers_cache) and not points_to_default_c_cache:
            return

        repo_root = Path(__file__).resolve().parents[3]
        cache_root = repo_root / ".hf_cache"
        cache_root.mkdir(parents=True, exist_ok=True)
        hub_dir = cache_root / "hub"
        transformers_dir = cache_root / "transformers"
        hub_dir.mkdir(parents=True, exist_ok=True)
        transformers_dir.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(cache_root)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
        os.environ["TRANSFORMERS_CACHE"] = str(transformers_dir)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    def _load_text_lora_model(self, adapter_dir: Path, base_model_name: str) -> nn.Module:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "Loading LoRA adapters requires 'peft'. Install it with: pip install peft>=0.12.0"
            ) from exc

        base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        return model.to(self.device).eval()

    def _resolve_visual_bundle_paths(self, adapter_path: Path) -> tuple[Path, Path] | None:
        if (adapter_path / "projector_stage2_best.pt").exists() and (
            adapter_path / "visual_lora_best" / "adapter_model.safetensors"
        ).exists():
            return adapter_path / "projector_stage2_best.pt", adapter_path / "visual_lora_best"

        if (adapter_path / "projector_stage1.pt").exists() and (
            adapter_path / "visual_lora_best" / "adapter_model.safetensors"
        ).exists():
            return adapter_path / "projector_stage1.pt", adapter_path / "visual_lora_best"

        if (adapter_path / "adapter_model.safetensors").exists() and (adapter_path.parent / "projector_stage2_best.pt").exists():
            return adapter_path.parent / "projector_stage2_best.pt", adapter_path

        if (adapter_path / "adapter_model.safetensors").exists() and (adapter_path.parent / "projector_stage1.pt").exists():
            return adapter_path.parent / "projector_stage1.pt", adapter_path

        return None

    def _load_visual_bundle_model(
        self,
        projector_path: Path,
        visual_lora_dir: Path,
        base_model_name: str,
    ) -> AgricultureMultiInputModel:
        self._load_notebook_style_visual_pipeline(
            projector_path=projector_path,
            visual_lora_dir=visual_lora_dir,
            base_model_name=base_model_name,
        )
        self.notebook_visual_mode = True
        return None

    def _load_notebook_style_visual_pipeline(
        self,
        projector_path: Path,
        visual_lora_dir: Path,
        base_model_name: str,
    ) -> None:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "Loading visual LoRA adapters requires 'peft'. Install it with: pip install peft>=0.12.0"
            ) from exc

        # 1) CLIP ViT-L/14 visual encoder — same as notebook training pipeline
        self.nb_vit = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14").to(self.device)
        self.nb_vit_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.nb_vit.eval()
        for param in self.nb_vit.parameters():
            param.requires_grad = False

        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        device_map = "auto" if self.device == "cuda" else None

        # 2) Base LLM — load agri LoRA first, merge, then stack visual LoRA on top.
        #    This mirrors the notebook's exact two-adapter stacking strategy:
        #
        #      base  →  PeftModel(agri_lora)  →  merge_and_unload()
        #            →  PeftModel(visual_lora)  →  set_adapter("visual")
        #
        llm = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

        repo_root = Path(__file__).resolve().parents[3]
        agri_lora_dir = os.getenv("AGRI_LORA_DIR", str(repo_root / "outputs" / "qwen_agri_lora"))
        has_agri = (
            Path(agri_lora_dir).exists()
            and (Path(agri_lora_dir) / "adapter_model.safetensors").exists()
        )

        if has_agri:
            llm = PeftModel.from_pretrained(llm, agri_lora_dir, adapter_name="agri")
            llm.set_adapter("agri")
            llm = llm.merge_and_unload()

        llm = PeftModel.from_pretrained(llm, str(visual_lora_dir), adapter_name="visual")
        llm.set_adapter("visual")
        llm.eval()
        self.nb_llm = llm

        # 3) Projector — same MLP architecture as NotebookStylePatchProjector
        vit_dim = int(self.nb_vit.config.hidden_size)
        llm_dim = int(self.nb_llm.config.hidden_size)
        projector = NotebookStylePatchProjector(vit_dim=vit_dim, llm_dim=llm_dim).to(self.device)
        if self.device == "cuda":
            projector = projector.half()
        projector.load_state_dict(torch.load(projector_path, map_location="cpu"))
        projector.eval()
        self.nb_projector = projector

    def _load_multimodal_model(self, adapter_dir: Path, fallback_model_name: str) -> AgricultureMultiInputModel:
        state = torch.load(adapter_dir / "adapter_state.pt", map_location="cpu")
        train_args = json.loads((adapter_dir / "training_args.json").read_text(encoding="utf-8"))

        model_name = train_args.get("model_name", fallback_model_name)
        hidden = AutoConfig.from_pretrained(model_name).hidden_size

        def in_dim(prefix: str) -> int:
            key = f"{prefix}.network.0.weight"
            if key not in state:
                raise KeyError(f"Missing '{key}' in adapter checkpoint.")
            return int(state[key].shape[1])

        cfg = AgricultureModelConfig(
            llm_hidden_size=hidden,
            crop_image=ProjectorConfig(
                input_dim=in_dim("crop_image_projector"),
                hidden_dim=int(train_args.get("projector_hidden_dim", 1024)),
                output_dim=hidden,
                num_layers=int(train_args.get("projector_layers", 2)),
                dropout=float(train_args.get("dropout", 0.1)),
            ),
            pdf_figure=ProjectorConfig(
                input_dim=in_dim("pdf_figure_projector"),
                hidden_dim=int(train_args.get("projector_hidden_dim", 1024)),
                output_dim=hidden,
                num_layers=int(train_args.get("projector_layers", 2)),
                dropout=float(train_args.get("dropout", 0.1)),
            ),
            audio=ProjectorConfig(
                input_dim=in_dim("audio_projector"),
                hidden_dim=int(train_args.get("projector_hidden_dim", 1024)),
                output_dim=hidden,
                num_layers=int(train_args.get("projector_layers", 2)),
                dropout=float(train_args.get("dropout", 0.1)),
            ),
            dropout=float(train_args.get("dropout", 0.1)),
        )

        model = AgricultureMultiInputModel.from_pretrained_llm(model_name, cfg)
        model.load_state_dict(state, strict=False)
        model.to(self.device).eval()

        self._ensure_vision_encoder(train_args.get("pdf_feature_model_name", "openai/clip-vit-base-patch32"))
        return model

    def _ensure_vision_encoder(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        if self.vision_model is not None and self.vision_processor is not None:
            return

        def _load_processor(name: str) -> None:
            self.vision_processor = None
            self.vision_processor = AutoProcessor.from_pretrained(name)

        try:
            _load_processor(model_name)
            self.vision_model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        except Exception as exc:
            fallback = "openai/clip-vit-base-patch32"
            if model_name == fallback:
                raise
            print(
                f"[vision] Failed to load '{model_name}' ({exc}). "
                f"Falling back to '{fallback}'."
            )
            _load_processor(fallback)
            self.vision_model = AutoModel.from_pretrained(fallback).to(self.device).eval()

    def _feature_tensor_from_output(self, output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output

        image_embeds = getattr(output, "image_embeds", None)
        if isinstance(image_embeds, torch.Tensor):
            return image_embeds

        pooler = getattr(output, "pooler_output", None)
        if isinstance(pooler, torch.Tensor):
            return pooler

        hidden = getattr(output, "last_hidden_state", None)
        if isinstance(hidden, torch.Tensor):
            return hidden.mean(dim=1)

        raise TypeError(f"Could not extract tensor features from vision output type: {type(output).__name__}")

    def _encode_images(self, images: list[Image.Image], expected_dim: int | None = None) -> torch.Tensor:
        if not images:
            raise ValueError("No images to encode.")
        self._ensure_vision_encoder(self.vision_model_name)
        assert self.vision_model is not None and self.vision_processor is not None

        inputs = self.vision_processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            features: torch.Tensor | None = None

            if hasattr(self.vision_model, "get_image_features"):
                try:
                    raw = self.vision_model.get_image_features(**inputs)
                    features = self._feature_tensor_from_output(raw)
                except Exception:
                    features = None

            if features is None:
                outputs = self.vision_model(**inputs)
                features = self._feature_tensor_from_output(outputs)

        if expected_dim is not None and features.shape[-1] != expected_dim:
            current_dim = int(features.shape[-1])
            raise ValueError(
                "Vision feature dimension mismatch: "
                f"encoder produced {current_dim}, projector expects {expected_dim}. "
                "Set VISION_MODEL_NAME to a compatible encoder for this projector checkpoint."
            )

        return features

    def _extract_pdf_figures(self, pdf_bytes: bytes, max_figures: int = 2) -> list[Image.Image]:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        images: list[Image.Image] = []
        try:
            for page_idx in range(len(document)):
                page = document.load_page(page_idx)
                for image_info in page.get_images(full=True):
                    xref = image_info[0]
                    base_image = document.extract_image(xref)
                    image = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                    if image.width < 64 or image.height < 64:
                        continue
                    images.append(image)
                    if len(images) >= max_figures:
                        return images
        finally:
            document.close()
        return images

    def _transcribe_audio_with_groq(self, audio_bytes: bytes, filename: str) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")

        headers = {"Authorization": f"Bearer {api_key}"}
        data = {
            "model": os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
            "response_format": "json",
            "temperature": "0",
        }
        files = {
            "file": (filename, io.BytesIO(audio_bytes), "application/octet-stream"),
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers=headers,
            data=data,
            files=files,
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("text", "")).strip()

    def _build_text_prompt(self, message: str, history: list[dict[str, str]] | None) -> str:
        """
        Build a prompt using Qwen's chat template — same format used throughout
        the notebook training pipeline (Cell 3: tokenizer.apply_chat_template).
        """
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": _AGRI_SYSTEM_PROMPT,
            }
        ]
        if history:
            messages.extend(history[-8:])
        messages.append({"role": "user", "content": message})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _truncate_text_to_token_budget(self, text: str, max_tokens: int) -> tuple[str, bool]:
        if not text or max_tokens <= 0:
            return text, False

        encoded = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(encoded) <= max_tokens:
            return text, False

        truncated = self.tokenizer.decode(encoded[:max_tokens], skip_special_tokens=True).strip()
        return truncated, True

    def _extract_pdf_text_context(self, pdf_bytes: bytes) -> str:
        extraction = extract_pdf_text(
            pdf_bytes,
            max_file_size_bytes=self.pdf_max_file_size_bytes,
            max_pages=self.pdf_text_max_pages,
            max_chars=self.pdf_text_max_chars,
        )
        text = extraction.text.strip()
        if not text:
            return ""

        text, token_truncated = self._truncate_text_to_token_budget(text, self.pdf_text_max_tokens)

        notes: list[str] = []
        if extraction.pages_used and extraction.page_count and extraction.pages_used < extraction.page_count:
            notes.append(f"first {extraction.pages_used} of {extraction.page_count} pages")
        if extraction.truncated or token_truncated:
            notes.append("truncated for token budget")

        header = "PDF text excerpt"
        if notes:
            header += f" ({'; '.join(notes)})"

        return f"{header}:\n{text}"

    def _build_supporting_context(self, transcript: str | None, pdf_text_context: str | None) -> str:
        sections: list[str] = []
        if transcript:
            sections.append(f"Audio transcript:\n{transcript.strip()}")
        if pdf_text_context:
            sections.append(pdf_text_context.strip())
            sections.append(
                "Use the PDF excerpt above when it is relevant. If the excerpt is insufficient for the answer, say so explicitly."
            )
        return "\n\n".join(section for section in sections if section.strip())

    def _append_supporting_context(self, message: str, supporting_context: str | None) -> str:
        base = message.strip()
        if not supporting_context:
            return base
        return f"{base}\n\n{supporting_context.strip()}"

    def _build_visual_prompt(self, message: str, history: list[dict[str, str]] | None) -> str:
        """
        Build the visual-augmented prompt using Qwen's chat template.
        The user content prepends a <image> marker so the model knows a
        visual context is prepended to the token sequence via inputs_embeds.
        This matches the prompting pattern used in train_projector.py stage 2.
        """
        visual_message = f"<image>\n{message}"
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": _AGRI_SYSTEM_PROMPT,
            }
        ]
        if history:
            messages.extend(history[-8:])
        messages.append({"role": "user", "content": visual_message})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _looks_degenerate(self, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return True

        if cleaned.count("(2023)") >= 4:
            return True

        if re.search(r"(\b\w+\b)(?:\s+\1){6,}", cleaned, flags=re.IGNORECASE):
            return True

        tokens = cleaned.split()
        if len(tokens) >= 30:
            unique_ratio = len(set(token.lower() for token in tokens)) / len(tokens)
            if unique_ratio < 0.2:
                return True

        return False

    def _infer_visual_intent(self, message: str) -> str:
        lowered = (message or "").lower()

        severity_tokens = [
            "how severe",
            "severity",
            "severe does",
            "how bad",
            "how advanced",
            "affected area",
            "extent of",
        ]
        evidence_tokens = [
            "visual sign",
            "visual signs",
            "visible sign",
            "visible signs",
            "what signs",
            "what symptoms",
            "support this diagnosis",
            "support the diagnosis",
            "evidence from the image",
            "what in the image",
            "what supports",
        ]
        prevention_tokens = [
            "prevent",
            "prevention",
            "next cycle",
            "next season",
            "avoid this again",
            "stop this from happening",
            "reduce recurrence",
        ]
        treatment_tokens = [
            "treat",
            "treatment",
            "manage this",
            "control this",
            "what should i do",
            "what do i do",
            "how do i manage",
            "how do i treat",
            "next step",
            "spray",
            "fungicide",
            "bactericide",
        ]
        disease_tokens = [
            "disease",
            "infect",
            "infection",
            "symptom",
            "blight",
            "mildew",
            "rust",
            "spot",
            "pest",
            "deficiency",
            "diagnos",
            "severe",
            "severity",
        ]
        crop_tokens = [
            "what plant",
            "which plant",
            "what crop",
            "which crop",
            "identify plant",
            "identify crop",
            "what is this",
            "what leaf",
            "which leaf",
            "plant is this",
            "crop is this",
        ]

        if any(token in lowered for token in crop_tokens):
            return "crop_id"
        if any(token in lowered for token in severity_tokens):
            return "severity"
        if any(token in lowered for token in evidence_tokens):
            return "evidence"
        if any(token in lowered for token in prevention_tokens):
            return "prevention"
        if any(token in lowered for token in treatment_tokens):
            return "treatment"
        if any(token in lowered for token in disease_tokens):
            return "disease"
        return "general"

    def _looks_off_topic_visual_response(self, text: str, message: str = "", intent: str | None = None) -> bool:
        lowered = text.lower().strip()
        if not lowered:
            return True

        obvious_noise = [
            "new york times",
            "subscribe",
            "twitter",
            "facebook",
            "blog post",
            "for all people",
            "for all places",
            "meaning remains unchanged",
        ]
        if any(token in lowered for token in obvious_noise):
            return True

        if self._looks_degenerate(text):
            return True

        inferred_intent = intent or self._infer_visual_intent(message)

        generic_refusal_markers = [
            "without more context",
            "without additional context",
            "if you have additional details",
            "i cannot provide accurate information",
            "i can't provide accurate information",
            "i cannot offer precise",
            "i can't offer precise",
            "not of a specific type",
            "not of any particular disease",
            "without knowing the exact nature",
            "help in identifying the correct disease",
            "found the image",
        ]

        visual_evidence_terms = [
            "spot",
            "spots",
            "lesion",
            "lesions",
            "yellowing",
            "chlorosis",
            "necrosis",
            "brown",
            "black",
            "dark",
            "mildew",
            "rust",
            "blight",
            "mosaic",
            "curl",
            "wilting",
            "edge",
            "margin",
            "powdery",
            "fungal",
        ]

        if inferred_intent == "general":
            return False

        if any(token in lowered for token in generic_refusal_markers):
            has_visual_evidence = any(token in lowered for token in visual_evidence_terms)
            if not has_visual_evidence:
                return True

        disease_signals = [
            "leaf",
            "crop",
            "disease",
            "spot",
            "blight",
            "mildew",
            "rust",
            "pest",
            "deficiency",
            "nutrient",
            "symptom",
            "confidence",
            "uncertain",
            "lesion",
            "yellowing",
            "chlorosis",
            "necrosis",
            "fungal",
        ]
        crop_signals = [
            "plant",
            "crop",
            "leaf",
            "grape",
            "apple",
            "tomato",
            "potato",
            "pepper",
            "corn",
            "healthy",
            "species",
            "likely",
        ]
        severity_signals = [
            "severity",
            "severe",
            "mild",
            "moderate",
            "low confidence",
            "high confidence",
            "cannot estimate",
            "single image",
            "extent",
            "affected",
        ]
        prevention_signals = [
            "prevent",
            "prevention",
            "next cycle",
            "next season",
            "sanitation",
            "rotate",
            "rotation",
            "resistant",
            "airflow",
            "irrigation",
            "monitor",
            "clean planting",
            "clean seed",
        ]
        treatment_signals = [
            "treat",
            "treatment",
            "manage",
            "control",
            "remove",
            "prune",
            "monitor",
            "spray",
            "fungicide",
            "bactericide",
            "confirm",
        ]
        evidence_signals = [
            "visible",
            "sign",
            "signs",
            "symptom",
            "symptoms",
            "spot",
            "spots",
            "lesion",
            "lesions",
            "yellowing",
            "margin",
            "edge",
            "dark",
            "brown",
            "black",
        ]

        if inferred_intent == "disease":
            has_signal = any(token in lowered for token in disease_signals)
            if not has_signal and len(lowered.split()) > 18:
                return True
        elif inferred_intent == "crop_id":
            has_signal = any(token in lowered for token in crop_signals)
            if not has_signal and len(lowered.split()) > 40:
                return True
        elif inferred_intent == "severity":
            has_signal = any(token in lowered for token in severity_signals)
            if not has_signal and len(lowered.split()) > 12:
                return True
        elif inferred_intent == "prevention":
            has_signal = any(token in lowered for token in prevention_signals)
            if not has_signal and len(lowered.split()) > 12:
                return True
        elif inferred_intent == "treatment":
            has_signal = any(token in lowered for token in treatment_signals)
            if not has_signal and len(lowered.split()) > 12:
                return True
        elif inferred_intent == "evidence":
            has_signal = any(token in lowered for token in evidence_signals)
            if not has_signal and len(lowered.split()) > 12:
                return True

        if len(lowered.split()) <= 2:
            return True

        return False

    def _cleanup_generated_text(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return ""

        lines = cleaned.splitlines()
        while lines:
            tail = lines[-1].strip()
            if re.fullmatch(r"\d+\.\s*(?:\*\*|__|[*_`]+)?", tail):
                lines.pop()
                continue
            if re.fullmatch(r"[-*]\s*(?:\*\*|__|[*_`]+)?", tail):
                lines.pop()
                continue
            break

        cleaned = "\n".join(lines).rstrip()

        trailing_tokens = ("**", "__", "```", "`", "*", "_")
        changed = True
        while changed and cleaned:
            changed = False
            for token in trailing_tokens:
                if cleaned.endswith(token):
                    cleaned = cleaned[: -len(token)].rstrip()
                    changed = True

        return cleaned.strip()

    def _infer_visual_response_shape(self, message: str) -> str:
        lowered = (message or "").lower()

        if any(token in lowered for token in ["table", "tabular", "in columns"]):
            return "table"
        if any(token in lowered for token in ["bullet", "bullets", "checklist"]):
            return "bullet_list"
        if any(
            token in lowered
            for token in [
                "step by step",
                "step-by-step",
                "steps",
                "what should i do",
                "what do i do",
                "how should i",
                "how do i treat",
                "treatment plan",
                "next step",
            ]
        ):
            return "steps"
        if any(token in lowered for token in ["compare", "difference", "versus", " vs ", "vs."]):
            return "comparison"
        if any(
            token in lowered
            for token in ["brief", "short", "concise", "summary", "summarize", "one sentence", "2-3 sentences"]
        ):
            return "brief"
        return "natural"

    def _build_visual_recovery_guidance(self, message: str, intent: str) -> str:
        shape = self._infer_visual_response_shape(message)
        guidance = [
            "Answer only about the agricultural image and stay grounded in visible evidence.",
            "If the image is not enough for a reliable answer, say 'Uncertain from image'.",
        ]

        if intent == "disease":
            guidance.append(
                "For disease questions, mention visible signs, the most likely issue, confidence, and next step only if the image supports them."
            )
        elif intent == "crop_id":
            guidance.append(
                "For identification questions, name the most likely crop or plant and mention uncertainty when appropriate."
            )
        elif intent == "severity":
            guidance.append(
                "For severity questions, estimate severity only if supported by the image. Otherwise say severity cannot be judged reliably from a single image and explain what extra field context is needed."
            )
        elif intent == "evidence":
            guidance.append(
                "For evidence questions, describe only the visible signs that the image actually supports and avoid jumping straight to treatment or prevention."
            )
        elif intent == "prevention":
            guidance.append(
                "For prevention questions, anchor on the most likely issue from the image, then give concise next-cycle prevention advice. If the issue is uncertain, clearly say that and give only low-risk prevention steps."
            )
        elif intent == "treatment":
            guidance.append(
                "For treatment questions, mention the most likely issue only if supported by the image and keep the advice cautious when confidence is low."
            )

        if shape == "table":
            guidance.append("Use a compact markdown table because the user asked for a table.")
        elif shape == "bullet_list":
            guidance.append("Use a short bullet list because the user asked for bullets.")
        elif shape == "steps":
            guidance.append("Use short action-oriented steps because the user asked what to do.")
        elif shape == "comparison":
            guidance.append("Use a brief comparison if the user is comparing possibilities.")
        elif shape == "brief":
            guidance.append("Keep the answer brief.")
        else:
            guidance.append("Use the most natural format for the question; do not force a fixed template.")

        return " ".join(guidance)

    def _build_refocused_visual_user_message(
        self,
        message: str,
        intent: str,
        supporting_context: str | None = None,
    ) -> str:
        parts = [message.strip()]
        if supporting_context:
            parts.append(supporting_context.strip())
        parts.append(self._build_visual_recovery_guidance(message, intent))
        return "\n\n".join(part for part in parts if part.strip())

    def _build_strict_visual_prompt(
        self,
        message: str,
        history: list[dict[str, str]] | None,
        intent: str,
        supporting_context: str | None = None,
    ) -> str:
        strict_message = f"<image>\n{self._build_refocused_visual_user_message(message, intent, supporting_context)}"
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _AGRI_SYSTEM_PROMPT}
        ]
        if history:
            messages.extend(history[-8:])
        messages.append({"role": "user", "content": strict_message})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def _generate_notebook_style_visual(self, image: Image.Image, question: str, history: list[dict[str, str]] | None = None) -> str:
        """
        Notebook-faithful visual inference:

        1. Encode the image with CLIP ViT-L/14 → take patch tokens (excluding CLS).
        2. Project patch tokens → LLM embedding space via the MLP projector.
        3. Build the text prompt using Qwen's chat template (NOT [INST]/[/INST]).
        4. Concatenate [visual_embeds | text_embeds] as inputs_embeds.
        5. Generate with the same hyperparameters as the notebook ask() function:
               temperature=0.7, do_sample=True, top_p=0.9, repetition_penalty=1.1
        6. Strip only the generated portion (after the prompt tokens).
        """
        if self.nb_vit is None or self.nb_vit_processor is None or self.nb_projector is None or self.nb_llm is None:
            raise RuntimeError("Notebook-style visual pipeline is not initialized.")

        # ── Step 1: encode image → patch tokens ──────────────────────────────
        pixel_values = (
            self.nb_vit_processor(images=image, return_tensors="pt")
            .pixel_values
            .to(self.device)
        )
        with torch.no_grad():
            vit_out = self.nb_vit(pixel_values=pixel_values)

        # last_hidden_state shape: (1, num_patches+1, vit_dim)
        # Drop CLS token (index 0), keep only patch tokens
        patch_tokens = vit_out.last_hidden_state[:, 1:, :]

        # ── Step 2: project to LLM embedding space ───────────────────────────
        patch_tokens = patch_tokens.to(dtype=next(self.nb_projector.parameters()).dtype)
        visual_embeds = self.nb_projector(patch_tokens)  # (1, num_patches, llm_dim)

        # ── Step 3: build prompt via Qwen chat template (matches notebook) ───
        prompt_text = self._build_visual_prompt(question, history)
        enc = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)

        # ── Step 4: get text embeddings and concatenate with visual embeds ───
        text_embeds = self.nb_llm.get_input_embeddings()(enc.input_ids)
        # Cast visual embeds to match text embed dtype (fp32 on CPU, fp16 on GPU)
        if visual_embeds.dtype != text_embeds.dtype:
            visual_embeds = visual_embeds.to(dtype=text_embeds.dtype)

        # Combined sequence: [visual patches | text tokens]
        combined_embeds = torch.cat([visual_embeds, text_embeds], dim=1)

        # Attention mask: 1 for all visual tokens + original text attention mask
        vis_mask = torch.ones(1, visual_embeds.shape[1], dtype=torch.long, device=self.device)
        combined_mask = torch.cat([vis_mask, enc.attention_mask], dim=1)

        # Track the prompt length so we can strip it from the decoded output
        prompt_token_len = combined_embeds.shape[1]

        # ── Step 5: generate — matching notebook hyperparameters exactly ─────
        #   From Cell 3 ask():
        #       max_new_tokens=256, temperature=0.7, do_sample=True,
        #       top_p=0.9, repetition_penalty=1.1
        output_ids = self.nb_llm.generate(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            max_new_tokens=self.visual_max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # ── Step 6: decode only the newly generated tokens ───────────────────
        # generate() with inputs_embeds returns the full sequence starting from
        # position 0, so we strip the prompt portion by length.
        generated_ids = output_ids[0][prompt_token_len:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return response

    def _ensure_clip_classifier(self) -> None:
        if self.clip_model is not None and self.clip_processor is not None:
            return
        model_name = "openai/clip-vit-base-patch32"
        self.clip_processor = AutoProcessor.from_pretrained(model_name)
        self.clip_model = CLIPModel.from_pretrained(model_name).to(self.device).eval()

    def _classify_visual_context(self, image: Image.Image) -> list[tuple[str, float]]:
        self._ensure_clip_classifier()
        assert self.clip_model is not None and self.clip_processor is not None

        labels = [
            "tomato leaf with early blight symptoms",
            "tomato leaf with late blight symptoms",
            "tomato leaf with bacterial spot symptoms",
            "tomato leaf with leaf mold symptoms",
            "tomato leaf with septoria leaf spot",
            "tomato leaf with yellow leaf curl virus",
            "tomato leaf with mosaic virus",
            "potato leaf with early blight symptoms",
            "potato leaf with late blight symptoms",
            "pepper leaf with bacterial spot symptoms",
            "grape leaf with black rot symptoms",
            "apple leaf with rust symptoms",
            "corn leaf with rust symptoms",
            "corn leaf with gray leaf spot",
            "healthy green crop leaf",
            "leaf showing nutrient deficiency or chlorosis",
            "leaf with powdery mildew",
            "leaf with insect pest damage",
        ]

        prompts = [f"a close-up photo of {label}" for label in labels]
        inputs = self.clip_processor(text=prompts, images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            probs = outputs.logits_per_image[0].softmax(dim=-1)
            top = torch.topk(probs, k=min(3, probs.shape[0]))

        ranked: list[tuple[str, float]] = []
        for idx, score in zip(top.indices.tolist(), top.values.tolist()):
            ranked.append((labels[idx], float(score)))
        return ranked

    def _parse_visual_match_label(self, label: str) -> dict[str, str | bool]:
        normalized = label.strip()
        crop = "uncertain"
        condition = normalized

        if " leaf with " in normalized:
            crop, condition = normalized.split(" leaf with ", 1)
        elif normalized.endswith(" leaf"):
            crop = normalized[:-5].strip()
            condition = "leaf symptoms"

        condition = condition.replace(" symptoms", "").strip()

        if normalized == "healthy green crop leaf":
            return {
                "crop": "uncertain",
                "condition": "healthy leaf",
                "family": "healthy",
                "is_healthy": True,
            }

        family = "general"
        if any(token in condition for token in ["blight", "rot", "mildew", "rust", "spot"]):
            family = "fungal_or_leaf_spot"
        elif "virus" in condition or "mosaic" in condition or "curl" in condition:
            family = "viral"
        elif "bacterial" in condition:
            family = "bacterial"
        elif "deficiency" in condition or "chlorosis" in condition:
            family = "nutrient"
        elif "pest" in condition or "insect" in condition:
            family = "pest"

        return {
            "crop": crop,
            "condition": condition,
            "family": family,
            "is_healthy": False,
        }

    def _prevention_guidance_for_match(self, family: str) -> list[str]:
        if family == "viral":
            return [
                "start with clean seedlings or propagation material",
                "remove infected plants early and control insect vectors",
                "keep weeds and volunteer hosts down between cycles",
            ]
        if family == "bacterial":
            return [
                "use clean seed or transplants and avoid handling wet foliage",
                "reduce splash spread with spacing and careful irrigation",
                "sanitize tools and remove infected residue after harvest",
            ]
        if family == "nutrient":
            return [
                "run a soil or tissue test before the next cycle",
                "correct the nutrient imbalance with a targeted fertilization plan",
                "keep irrigation uniform so uptake is more consistent",
            ]
        if family == "pest":
            return [
                "scout early and often in the next cycle",
                "remove alternate hosts and weed pressure around the crop",
                "use an IPM plan with thresholds instead of reacting late",
            ]
        if family == "healthy":
            return [
                "keep the current sanitation and irrigation practices consistent",
                "continue routine scouting so new symptoms are caught early",
                "avoid unnecessary sprays unless field evidence supports them",
            ]
        return [
            "remove infected residue and prune for better airflow between cycles",
            "avoid prolonged leaf wetness and repeated overhead irrigation",
            "start the next cycle with clean planting material and early scouting",
        ]

    def _treatment_guidance_for_match(self, family: str) -> list[str]:
        if family == "viral":
            return [
                "confirm the diagnosis before treating because viral issues do not respond to fungicides",
                "rogue clearly infected plants and focus on vector control",
                "protect nearby healthy plants by reducing insect transmission",
            ]
        if family == "bacterial":
            return [
                "remove heavily affected tissue where practical and avoid working wet plants",
                "reduce splash spread and follow crop-specific bactericide guidance only after confirmation",
                "monitor nearby leaves closely because bacterial spread can accelerate after rain or irrigation splash",
            ]
        if family == "nutrient":
            return [
                "confirm the nutrient imbalance with crop and soil context",
                "correct the likely deficiency gradually rather than over-applying inputs",
                "recheck new growth after irrigation and feeding adjustments",
            ]
        if family == "pest":
            return [
                "confirm the pest source by checking leaf undersides and nearby plants",
                "remove badly damaged tissue if practical and use an IPM response matched to the pest",
                "track whether damage is increasing before escalating control measures",
            ]
        return [
            "confirm the diagnosis before choosing a crop-protection product",
            "remove badly affected tissue where practical and reduce leaf wetness",
            "monitor new growth and use crop-specific control only after the likely issue is clearer",
        ]

    def _build_visual_fallback_answer(self, images: list[Image.Image], message: str, intent: str) -> str | None:
        if not images:
            return None

        try:
            ranked = self._classify_visual_context(images[0])
        except Exception:
            return None

        if not ranked:
            return None

        top_label, top_score = ranked[0]
        confidence = "low"
        if top_score >= 0.55:
            confidence = "high"
        elif top_score >= 0.35:
            confidence = "medium"

        crop_votes: list[str] = []
        for label, _ in ranked:
            if " leaf" in label:
                crop_votes.append(label.split(" leaf", 1)[0])

        likely_crop = crop_votes[0] if crop_votes else "uncertain"
        alt_crops = [crop for crop in crop_votes[1:] if crop != likely_crop]
        alt_crop_text = ", ".join(alt_crops[:2]) if alt_crops else "none"

        alternatives = ", ".join(f"{label} ({score:.0%})" for label, score in ranked[1:3])
        if not alternatives:
            alternatives = "none"

        response_shape = self._infer_visual_response_shape(message)
        parsed = self._parse_visual_match_label(top_label)
        likely_condition = str(parsed["condition"])
        likely_family = str(parsed["family"])
        likely_issue_text = likely_condition if likely_condition != "healthy leaf" else "no obvious disease class"

        if intent == "severity":
            if response_shape == "table":
                return (
                    "| Item | Estimate |\n"
                    "| --- | --- |\n"
                    f"| Closest visual match | {top_label} |\n"
                    f"| Match confidence | {confidence} ({top_score:.0%}) |\n"
                    "| Severity estimate | Not reliable from a single image |\n"
                    "| What to check next | Percent leaf area affected across multiple leaves and plants |"
                )
            if response_shape in {"bullet_list", "steps"}:
                return (
                    f"- Closest visual match: {top_label} ({top_score:.0%}, {confidence} confidence)\n"
                    "- Severity estimate: not reliable from a single image\n"
                    "- What to check next: percent leaf area affected across multiple leaves and plants\n"
                    "- Practical note: use field-wide incidence, not one leaf, to grade severity"
                )
            return (
                f"The closest visual match is '{top_label}' ({top_score:.0%}, {confidence} confidence), "
                "but I cannot estimate severity reliably from this single image alone. "
                "Severity should be judged from how much leaf area is affected and how many leaves or plants show the same pattern across the field."
            )

        if intent == "evidence":
            evidence_points: list[str] = []
            lowered_label = top_label.lower()
            if any(token in lowered_label for token in ["spot", "rot", "blight"]):
                evidence_points.append("small dark lesions or spots are visible on the leaf surface")
            if any(token in lowered_label for token in ["rust", "chlorosis", "yellow"]):
                evidence_points.append("some discoloration or chlorotic areas may be present")
            if not evidence_points:
                evidence_points.append("the image suggests localized leaf damage, but the exact symptom pattern is unclear")

            if response_shape == "table":
                return (
                    "| Item | Observation |\n"
                    "| --- | --- |\n"
                    f"| Closest visual match | {top_label} |\n"
                    f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                    f"| Visible sign 1 | {evidence_points[0]} |\n"
                    f"| Visible sign 2 | {evidence_points[1] if len(evidence_points) > 1 else 'limited by image quality'} |\n"
                    "| Limitation | This is a low-confidence visual estimate, not a confirmed diagnosis |"
                )
            if response_shape in {"bullet_list", "steps"}:
                return (
                    f"- Closest visual match: {top_label} ({top_score:.0%}, {confidence} confidence)\n"
                    f"- Visible sign: {evidence_points[0]}\n"
                    f"- Visible sign: {evidence_points[1] if len(evidence_points) > 1 else 'image quality limits finer symptom reading'}\n"
                    "- Limitation: this supports a tentative visual impression, not a confirmed diagnosis"
                )
            return (
                f"The closest visual match is '{top_label}' ({top_score:.0%}, {confidence} confidence). "
                f"The image appears to show {evidence_points[0]}, and "
                f"{evidence_points[1] if len(evidence_points) > 1 else 'the image quality limits a more precise symptom read'}. "
                "That supports only a tentative visual impression rather than a confirmed diagnosis."
            )

        if intent == "prevention":
            prevention_steps = self._prevention_guidance_for_match(likely_family)
            if response_shape == "table":
                return (
                    "| Item | Recommendation |\n"
                    "| --- | --- |\n"
                    f"| Closest visual match | {top_label} |\n"
                    f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                    f"| Next-cycle priority 1 | {prevention_steps[0]} |\n"
                    f"| Next-cycle priority 2 | {prevention_steps[1]} |\n"
                    f"| Next-cycle priority 3 | {prevention_steps[2]} |"
                )
            return (
                f"If this is indeed {likely_issue_text} on {likely_crop}, the next-cycle focus should be to "
                f"{prevention_steps[0]}, {prevention_steps[1]}, and {prevention_steps[2]}. "
                f"The visual match is only {top_score:.0%} ({confidence} confidence), so treat this as cautious prevention advice rather than a confirmed diagnosis."
            )

        if intent == "treatment":
            treatment_steps = self._treatment_guidance_for_match(likely_family)
            if response_shape == "table":
                return (
                    "| Item | Recommendation |\n"
                    "| --- | --- |\n"
                    f"| Closest visual match | {top_label} |\n"
                    f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                    f"| Immediate action 1 | {treatment_steps[0]} |\n"
                    f"| Immediate action 2 | {treatment_steps[1]} |\n"
                    f"| Immediate action 3 | {treatment_steps[2]} |"
                )
            return (
                f"The closest visual match is '{top_label}' ({top_score:.0%}, {confidence} confidence). "
                f"My cautious next step would be to {treatment_steps[0]}, then {treatment_steps[1]}, and {treatment_steps[2]}. "
                "Because the match is low-confidence, confirm the issue before committing to a specific product."
            )

        if intent == "crop_id":
            if response_shape == "table":
                return (
                    "| Item | Estimate |\n"
                    "| --- | --- |\n"
                    f"| Likely crop/plant | {likely_crop} |\n"
                    f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                    f"| Alternative guesses | {alt_crop_text} |\n"
                    "| Note | Visual estimate only, not a confirmed identification |"
                )
            if response_shape in {"bullet_list", "steps"}:
                return (
                    f"- Likely crop/plant: {likely_crop}\n"
                    f"- Confidence: {confidence} ({top_score:.0%})\n"
                    f"- Alternative guesses: {alt_crop_text}\n"
                    "- Note: This is a visual estimate, not a confirmed identification"
                )
            return (
                f"Likely crop/plant: {likely_crop}. "
                f"Confidence: {confidence} ({top_score:.0%}). "
                f"Alternative crop guesses: {alt_crop_text}. "
                "This is a visual estimate, not a lab-confirmed identification."
            )

        if intent == "general":
            if response_shape == "table":
                return (
                    "| Item | Estimate |\n"
                    "| --- | --- |\n"
                    f"| Best visual match | {top_label} |\n"
                    f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                    f"| Alternative matches | {alternatives} |\n"
                    "| Next input | Share crop name and the decision you need help with |"
                )
            if response_shape in {"bullet_list", "steps"}:
                return (
                    f"- Best visual match: {top_label} ({top_score:.0%}, {confidence} confidence)\n"
                    f"- Alternative matches: {alternatives}\n"
                    "- Limitation: I could not answer the full question reliably from the image alone\n"
                    "- Next input: Share crop name and what decision you need help with"
                )
            return (
                "I could not reliably answer that exact question from the image alone. "
                f"Closest visual match is '{top_label}' ({top_score:.0%}, {confidence} confidence). "
                f"Alternative matches: {alternatives}. "
                "If you share crop name and what decision you need (identify, severity, treatment), I can answer more directly."
            )

        if response_shape == "table":
            return (
                "| Item | Estimate |\n"
                "| --- | --- |\n"
                f"| Best visual match | {top_label} |\n"
                f"| Confidence | {confidence} ({top_score:.0%}) |\n"
                f"| Alternative matches | {alternatives} |\n"
                "| Note | Visual similarity estimate only, not a confirmed diagnosis |\n"
                "| Next step | Share crop name and a clearer close-up of both sides of the leaf |"
            )
        if response_shape in {"bullet_list", "steps"}:
            return (
                f"- Best visual match: {top_label} ({top_score:.0%})\n"
                f"- Confidence: {confidence}\n"
                f"- Alternative matches: {alternatives}\n"
                "- Note: This is a visual similarity estimate, not a confirmed diagnosis\n"
                "- Next step: Share crop name and a clearer close-up of both sides of the leaf"
            )
        return (
            f"The image most closely matches '{top_label}' ({top_score:.0%}, {confidence} confidence), "
            "but this remains a visual similarity estimate rather than a confirmed diagnosis. "
            f"Alternative matches include {alternatives}. "
            "Share crop name and a clearer close-up of both sides of the leaf for better guidance."
        )

    def _build_uncertain_visual_answer(self, message: str, intent: str) -> str:
        response_shape = self._infer_visual_response_shape(message)

        if response_shape == "table":
            return (
                "| Item | Status |\n"
                "| --- | --- |\n"
                f"| Request type | {intent} |\n"
                "| Assessment | Uncertain from image |\n"
                "| Limitation | The image does not provide enough reliable visual evidence |\n"
                "| Best next input | Clearer close-up image in daylight plus crop name/location |"
            )
        if response_shape in {"bullet_list", "steps"}:
            return (
                "- Assessment: Uncertain from image\n"
                "- Limitation: I do not have enough reliable visual evidence\n"
                "- Best next input: A clearer close-up image in daylight\n"
                "- Helpful context: Crop name, location, and when symptoms started"
            )

        if intent == "crop_id":
            return (
                "I cannot identify the crop confidently from this image alone. "
                "A clearer close-up in daylight plus the crop context would help narrow it down."
            )
        if intent == "evidence":
            return (
                "I cannot point to reliable visual signs from this image alone. "
                "A sharper close-up in daylight would help isolate the symptom pattern."
            )
        if intent == "severity":
            return (
                "I cannot judge severity reliably from this single image alone. "
                "A field-level view plus several close-ups would be needed to estimate how widespread or advanced the issue is."
            )
        if intent == "prevention":
            return (
                "I cannot identify the issue confidently enough from this image alone to give disease-specific prevention advice. "
                "The safest next-cycle steps are sanitation, clean planting material, better airflow, and early scouting."
            )
        if intent == "treatment":
            return (
                "I cannot identify the issue confidently enough from this image alone to give disease-specific treatment advice. "
                "The safest next step is to confirm the diagnosis and avoid committing to a product based on a low-confidence image read."
            )
        if intent == "disease":
            return (
                "I cannot diagnose the issue confidently from this image alone. "
                "A clearer close-up in daylight, plus the crop name and symptom timeline, would help."
            )
        return "I can see the image, but I need a clearer close-up or a more specific question to answer reliably."

    def _generate_text_only(self, prompt: str) -> str:
        assert self.text_model is not None
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.text_model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=4,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = out[0][encoded["input_ids"].shape[1]:]
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return self._cleanup_generated_text(decoded)

    def _generate_multimodal(
        self,
        prompt: str,
        crop_image_features: torch.Tensor | None,
        pdf_figure_features: torch.Tensor | None,
    ) -> str:
        assert self.multimodal_model is not None
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        built = self.multimodal_model.build_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            crop_image_features=crop_image_features,
            pdf_figure_features=pdf_figure_features,
            audio_features=None,
        )

        base_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
        )

        with torch.inference_mode():
            out = self.multimodal_model.llm.generate(
                inputs_embeds=built.inputs_embeds,
                attention_mask=built.attention_mask,
                do_sample=False,
                **base_kwargs,
            )

        input_len = int(built.attention_mask.shape[1])
        generated = out[0][input_len:]
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not self._looks_degenerate(decoded):
            return self._cleanup_generated_text(decoded)

        with torch.inference_mode():
            retry = self.multimodal_model.llm.generate(
                inputs_embeds=built.inputs_embeds,
                attention_mask=built.attention_mask,
                do_sample=True,
                temperature=0.35,
                top_p=0.9,
                **base_kwargs,
            )
        retry_generated = retry[0][input_len:]
        retried = self.tokenizer.decode(retry_generated, skip_special_tokens=True).strip()
        if not self._looks_degenerate(retried):
            return self._cleanup_generated_text(retried)
        return self._cleanup_generated_text(decoded)

    def chat(
        self,
        message: str,
        history: list[dict[str, str]] | None,
        image_bytes: bytes | None,
        pdf_bytes: bytes | None,
        audio_bytes: bytes | None,
        audio_filename: str,
    ) -> ChatResult:
        transcript = None
        used_modalities: list[str] = []
        visual_inputs: list[Image.Image] = []

        if audio_bytes is not None:
            transcript = self._transcribe_audio_with_groq(audio_bytes, audio_filename)
            if transcript:
                used_modalities.append("audio_text")

        crop_image_features = None
        image_obj: Image.Image | None = None
        if image_bytes is not None:
            image_obj = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            visual_inputs.append(image_obj)
            if self.multimodal_model is not None:
                expected_dim = int(self.multimodal_model.config.crop_image.input_dim)
                crop_image_features = self._encode_images([image_obj], expected_dim=expected_dim).unsqueeze(0)
            used_modalities.append("image")

        pdf_text_context = ""
        pdf_figure_features = None
        if pdf_bytes is not None:
            pdf_used = False
            pdf_text_context = self._extract_pdf_text_context(pdf_bytes)
            if pdf_text_context:
                pdf_used = True
                used_modalities.append("pdf_text")

            if self.multimodal_model is not None:
                figures = self._extract_pdf_figures(pdf_bytes)
                if figures:
                    pdf_used = True
                    visual_inputs.extend(figures)
                    expected_dim = int(self.multimodal_model.config.pdf_figure.input_dim)
                    pdf_figure_features = self._encode_images(figures, expected_dim=expected_dim).unsqueeze(0)
            if pdf_used and "pdf" not in used_modalities:
                used_modalities.append("pdf")

        supporting_context = self._build_supporting_context(transcript, pdf_text_context)
        effective_message = self._append_supporting_context(message, supporting_context)
        prompt = self._build_text_prompt(effective_message, history)

        has_visual_features = crop_image_features is not None or pdf_figure_features is not None
        has_visual_inputs = bool(visual_inputs)

        if self.notebook_visual_mode and has_visual_inputs:
            visual_source = image_obj if image_obj is not None else visual_inputs[0]
            # Pass history so the visual prompt is built with Qwen chat template + context
            answer = self._generate_notebook_style_visual(visual_source, effective_message, history)
        elif self.multimodal_model is not None and has_visual_features:
            answer = self._generate_multimodal(
                prompt=prompt,
                crop_image_features=crop_image_features,
                pdf_figure_features=pdf_figure_features,
            )
        elif self.text_model is not None:
            answer = self._generate_text_only(prompt)
        elif self.multimodal_model is not None:
            answer = self._generate_multimodal(
                prompt=prompt,
                crop_image_features=crop_image_features,
                pdf_figure_features=pdf_figure_features,
            )
        else:
            raise RuntimeError("No loaded model available for generation.")

        visual_intent = self._infer_visual_intent(message)

        if has_visual_inputs and self._looks_off_topic_visual_response(answer, message=message, intent=visual_intent):
            fallback_answer = self._build_visual_fallback_answer(visual_inputs, message=message, intent=visual_intent)
            if fallback_answer is not None:
                answer = fallback_answer
            else:
                answer = self._build_uncertain_visual_answer(message=message, intent=visual_intent)

        return ChatResult(answer=answer, transcript=transcript, used_modalities=used_modalities)
