from __future__ import annotations

import torch.nn as nn

from agri_mllm.modeling.config import ProjectorConfig


class MLPProjector(nn.Module):
    """Projects modality encoder features into the LLM hidden space."""

    def __init__(self, config: ProjectorConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = config.input_dim

        for layer_idx in range(config.num_layers - 1):
            layers.append(nn.Linear(in_dim, config.hidden_dim))
            if config.use_layernorm:
                layers.append(nn.LayerNorm(config.hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(config.dropout))
            in_dim = config.hidden_dim

        layers.append(nn.Linear(in_dim, config.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)
