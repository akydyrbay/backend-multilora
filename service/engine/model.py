"""Load the frozen base (fp16 on GPU, fp32 on CPU for tests) and wrap its target linears for routed LoRA."""

from __future__ import annotations

import os

import torch
from torch import nn

from .lora import RouteContext, inject

BASE_MODEL = "Qwen/Qwen3-0.6B"


def model_path() -> str:
    return os.environ.get("SOUP_MODEL_PATH", BASE_MODEL)


def _no_gqa_sdpa() -> None:
    """On CUDA, HF passes enable_gqa=True to SDPA when there is no attention mask (e.g. a one-row micro-batch). On a
    T4 (sm75) that runs the fp32 math kernel; repeating the KV heads instead keeps the fp16 memory-efficient kernel."""
    from transformers.integrations import sdpa_attention

    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False


def prepare(model: nn.Module) -> RouteContext:
    _no_gqa_sdpa()
    model.requires_grad_(False)
    model.eval()  # dropout off everywhere; LoRA dropout is 0
    model.config.use_cache = False
    ctx = RouteContext()
    inject(model, ctx)
    return ctx


def load_base(device: str | torch.device) -> tuple[nn.Module, RouteContext]:
    from transformers import AutoModelForCausalLM

    device = torch.device(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path(), dtype=dtype, attn_implementation="sdpa").to(device)
    return model, prepare(model)
