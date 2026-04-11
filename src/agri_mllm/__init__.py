"""Core package for the agricultural multimodal assistant."""

from agri_mllm.modeling.architecture import AgricultureMultiInputModel
from agri_mllm.modeling.config import AgricultureModelConfig

__all__ = ["AgricultureModelConfig", "AgricultureMultiInputModel"]
