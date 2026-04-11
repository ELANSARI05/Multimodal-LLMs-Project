from dataclasses import dataclass

import torch


@dataclass(slots=True)
class ModalityFeatures:
    name: str
    values: torch.Tensor


@dataclass(slots=True)
class BuildInputsResult:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor | None
    prefix_token_counts: dict[str, int]


@dataclass(slots=True)
class ForwardDebugInfo:
    prefix_token_counts: dict[str, int]
    total_prefix_tokens: int
    input_embed_shape: tuple[int, ...]
    attention_mask_shape: tuple[int, ...]
