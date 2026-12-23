"""StoryLLM: From-scratch modern mini-GPT + Apple MLX LoRA portfolio project."""

from .config import ModelConfig, TrainConfig, get_preset
from .model import StoryGPT

__all__ = ["ModelConfig", "TrainConfig", "StoryGPT", "get_preset"]
