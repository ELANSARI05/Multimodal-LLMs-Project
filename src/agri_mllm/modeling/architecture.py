from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from agri_mllm.modeling.config import AgricultureModelConfig
from agri_mllm.modeling.projectors import MLPProjector
from agri_mllm.modeling.types import BuildInputsResult, ForwardDebugInfo, ModalityFeatures


class AgricultureMultiInputModel(nn.Module):
    """
    Multimodal wrapper around a causal LLM.

    Expected upstream features:
    - crop_image_features: embeddings from a vision encoder for crop or field images
    - pdf_figure_features: embeddings from a vision encoder for extracted PDF figures
    - audio_features: embeddings from an audio encoder, or features derived post-ASR
    """

    MODALITY_TO_INDEX = {
        "crop_image": 0,
        "pdf_figure": 1,
        "audio": 2,
    }

    def __init__(self, llm: nn.Module, config: AgricultureModelConfig) -> None:
        super().__init__()
        self.llm = llm
        self.config = config

        self.crop_image_projector = MLPProjector(config.crop_image)
        self.pdf_figure_projector = MLPProjector(config.pdf_figure)
        self.audio_projector = MLPProjector(config.audio)

        self.input_layer_norm = nn.LayerNorm(config.llm_hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

        self.modality_embeddings = nn.Embedding(
            num_embeddings=len(self.MODALITY_TO_INDEX),
            embedding_dim=config.llm_hidden_size,
        )

    @classmethod
    def from_pretrained_llm(
        cls,
        model_name: str,
        config: AgricultureModelConfig,
        **model_kwargs: Any,
    ) -> "AgricultureMultiInputModel":
        from transformers import AutoModelForCausalLM

        llm = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        return cls(llm=llm, config=config)

    def freeze_backbones(self) -> None:
        for param in self.llm.parameters():
            param.requires_grad = False

    def unfreeze_llm_layers(self, num_last_layers: int) -> None:
        model = getattr(self.llm, "model", None)
        layers = getattr(model, "layers", None)
        if layers is None:
            raise ValueError("This LLM does not expose model.layers, so selective unfreezing is unavailable.")

        for layer in layers[-num_last_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def train_adapters_only(self) -> None:
        self.freeze_backbones()
        trainable_modules: list[nn.Module] = [
            self.input_layer_norm,
            self.modality_embeddings,
        ]

        if self.config.train_crop_image_adapter:
            trainable_modules.append(self.crop_image_projector)
        if self.config.train_pdf_figure_adapter:
            trainable_modules.append(self.pdf_figure_projector)
        if self.config.train_audio_adapter:
            trainable_modules.append(self.audio_projector)

        for module in trainable_modules:
            for param in module.parameters():
                param.requires_grad = True

    def _ensure_sequence(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 2:
            return tensor.unsqueeze(1)
        if tensor.dim() != 3:
            raise ValueError(
                f"Expected modality features to have shape [batch, dim] or [batch, seq, dim], got {tuple(tensor.shape)}."
            )
        return tensor

    def _project_modality(self, modality: ModalityFeatures) -> torch.Tensor:
        features = self._ensure_sequence(modality.values)

        if modality.name == "crop_image":
            projected = self.crop_image_projector(features)
        elif modality.name == "pdf_figure":
            projected = self.pdf_figure_projector(features)
        elif modality.name == "audio":
            projected = self.audio_projector(features)
        else:
            raise ValueError(f"Unsupported modality: {modality.name}")

        if self.config.add_modality_embeddings:
            modality_index = self.MODALITY_TO_INDEX[modality.name]
            modality_token = self.modality_embeddings.weight[modality_index]
            projected = projected + modality_token.view(1, 1, -1)

        return projected

    def _collect_prefix_tokens(
        self,
        crop_image_features: torch.Tensor | None = None,
        pdf_figure_features: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
        crop_image_mask: torch.Tensor | None = None,
        pdf_figure_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, int]]:
        features_by_name = {
            "crop_image": crop_image_features,
            "pdf_figure": pdf_figure_features,
            "audio": audio_features,
        }
        masks_by_name = {
            "crop_image": crop_image_mask,
            "pdf_figure": pdf_figure_mask,
            "audio": audio_mask,
        }
        enabled_by_name = {
            "crop_image": self.config.train_crop_image_adapter,
            "pdf_figure": self.config.train_pdf_figure_adapter,
            "audio": self.config.train_audio_adapter,
        }

        prefix_tokens: list[torch.Tensor] = []
        prefix_masks: list[torch.Tensor] = []
        prefix_token_counts: dict[str, int] = {}

        for modality_name in self.config.modality_order:
            if not enabled_by_name.get(modality_name, True):
                prefix_token_counts[modality_name] = 0
                continue

            values = features_by_name[modality_name]
            if values is None:
                prefix_token_counts[modality_name] = 0
                continue

            projected = self._project_modality(ModalityFeatures(name=modality_name, values=values))
            prefix_tokens.append(projected)
            mask = masks_by_name[modality_name]
            if mask is None:
                mask = torch.ones(
                    projected.size(0),
                    projected.size(1),
                    device=projected.device,
                    dtype=torch.long,
                )
            prefix_masks.append(mask.to(device=projected.device, dtype=torch.long))
            prefix_token_counts[modality_name] = projected.size(1)

        return prefix_tokens, prefix_masks, prefix_token_counts

    def build_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        crop_image_features: torch.Tensor | None = None,
        pdf_figure_features: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
        crop_image_mask: torch.Tensor | None = None,
        pdf_figure_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
    ) -> BuildInputsResult:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        text_embeddings = self.llm.get_input_embeddings()(input_ids)
        prefix_tokens, prefix_masks, prefix_token_counts = self._collect_prefix_tokens(
            crop_image_features=crop_image_features,
            pdf_figure_features=pdf_figure_features,
            audio_features=audio_features,
            crop_image_mask=crop_image_mask,
            pdf_figure_mask=pdf_figure_mask,
            audio_mask=audio_mask,
        )

        if prefix_tokens:
            multimodal_prefix = torch.cat(prefix_tokens, dim=1)
            inputs_embeds = torch.cat((multimodal_prefix, text_embeddings), dim=1)
            prefix_attention = torch.cat(prefix_masks, dim=1).to(
                device=attention_mask.device,
                dtype=attention_mask.dtype,
            )
            extended_attention_mask = torch.cat((prefix_attention, attention_mask), dim=1)
        else:
            inputs_embeds = text_embeddings
            extended_attention_mask = attention_mask

        total_prefix_tokens = sum(prefix_token_counts.values())
        if labels is not None and total_prefix_tokens > 0:
            prefix_labels = torch.full(
                (labels.size(0), total_prefix_tokens),
                fill_value=self.config.ignore_index,
                device=labels.device,
                dtype=labels.dtype,
            )
            extended_labels = torch.cat((prefix_labels, labels), dim=1)
        else:
            extended_labels = labels

        inputs_embeds = self.input_layer_norm(self.dropout(inputs_embeds))
        llm_input_dtype = self.llm.get_input_embeddings().weight.dtype
        inputs_embeds = inputs_embeds.to(dtype=llm_input_dtype)
        return BuildInputsResult(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
            labels=extended_labels,
            prefix_token_counts=prefix_token_counts,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        crop_image_features: torch.Tensor | None = None,
        pdf_figure_features: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
        crop_image_mask: torch.Tensor | None = None,
        pdf_figure_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        return_debug_info: bool = False,
        **llm_kwargs: Any,
    ):
        built = self.build_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            crop_image_features=crop_image_features,
            pdf_figure_features=pdf_figure_features,
            audio_features=audio_features,
            crop_image_mask=crop_image_mask,
            pdf_figure_mask=pdf_figure_mask,
            audio_mask=audio_mask,
        )

        output = self.llm(
            inputs_embeds=built.inputs_embeds,
            attention_mask=built.attention_mask,
            labels=built.labels,
            **llm_kwargs,
        )

        if not return_debug_info:
            return output

        debug = ForwardDebugInfo(
            prefix_token_counts=built.prefix_token_counts,
            total_prefix_tokens=sum(built.prefix_token_counts.values()),
            input_embed_shape=tuple(built.inputs_embeds.shape),
            attention_mask_shape=tuple(built.attention_mask.shape),
        )
        return {"model_output": output, "debug": debug}
