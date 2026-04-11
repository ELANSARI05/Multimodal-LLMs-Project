from dataclasses import dataclass, field


@dataclass(slots=True)
class ProjectorConfig:
    input_dim: int
    hidden_dim: int
    output_dim: int
    num_layers: int = 2
    dropout: float = 0.1
    use_layernorm: bool = True


@dataclass(slots=True)
class AgricultureModelConfig:
    llm_hidden_size: int
    crop_image: ProjectorConfig
    pdf_figure: ProjectorConfig
    audio: ProjectorConfig
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    add_modality_embeddings: bool = True
    train_crop_image_adapter: bool = True
    train_pdf_figure_adapter: bool = True
    train_audio_adapter: bool = True
    modality_order: tuple[str, ...] = field(
        default_factory=lambda: ("crop_image", "pdf_figure", "audio")
    )
    ignore_index: int = -100
