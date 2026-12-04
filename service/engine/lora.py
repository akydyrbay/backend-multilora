"""Per-job LoRA adapters, routed per row inside a shared forward over one frozen base.

Every target nn.Linear of the base is wrapped in a RoutedLoRALinear. Before a forward, the engine sets the shared
RouteContext to a list of segments (row_start, row_end, adapter): rows of a micro-batch are contiguous per job, and
a row only ever goes through its own job's A/B. A job's gradients therefore come only from its own rows.
"""

from __future__ import annotations

import json
import math
import os
import tempfile

import torch
from torch import nn

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ALL_TARGETS = ATTN + MLP


def module_key(layer: int, proj: str) -> str:
    return f"layers.{layer}.{'self_attn' if proj in ATTN else 'mlp'}.{proj}"


class RouteContext:
    """Shared by all wrappers of one model: which rows of the current micro-batch use which adapter."""

    def __init__(self) -> None:
        self.segments: list[tuple[int, int, "JobLoRA"]] = []


class RoutedLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, key: str, ctx: RouteContext) -> None:
        super().__init__()
        self.base, self.key, self.ctx = base, key, ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        segs = self.ctx.segments
        if not segs:
            return y
        parts, touched = [], False
        for s, e, ad in segs:
            ab = ad.weights.get(self.key)
            if ab is None:
                parts.append(y[s:e])
                continue
            a, b = ab
            xs = x[s:e]
            # Out of place (no CopySlices). Masters stay fp32; the matmuls run in the activation dtype.
            parts.append(y[s:e] + (xs @ a.to(xs.dtype).t()) @ (b.to(xs.dtype).t() * ad.scaling))
            touched = True
        if not touched:
            return y
        if segs[0][0] != 0 or segs[-1][1] != y.shape[0]:
            raise RuntimeError("route segments must cover every row of the micro-batch")
        return parts[0] if len(parts) == 1 else torch.cat(parts, 0)


def inject(model: nn.Module, ctx: RouteContext) -> int:
    """Wrap every target linear of every decoder layer (whatever targets a given job uses)."""
    n = 0
    for i, layer in enumerate(model.model.layers):
        for proj in ALL_TARGETS:
            parent = layer.self_attn if proj in ATTN else layer.mlp
            lin = getattr(parent, proj)
            if isinstance(lin, RoutedLoRALinear):
                continue
            setattr(parent, proj, RoutedLoRALinear(lin, module_key(i, proj), ctx))
            n += 1
    return n


class JobLoRA:
    """One job's LoRA: fp32 master A (r x in, Kaiming-uniform as in PEFT) and B (out x r, zeros) per target module."""

    def __init__(self, model: nn.Module, r: int, alpha: float, targets: list[str], seed: int, device) -> None:
        self.r, self.alpha, self.targets = int(r), float(alpha), [t for t in ALL_TARGETS if t in set(targets)]
        self.scaling = self.alpha / self.r
        g = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFF_FFFF_FFFF_FFFF)
        self.weights: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        for i, layer in enumerate(model.model.layers):
            for proj in self.targets:
                parent = layer.self_attn if proj in ATTN else layer.mlp
                lin = getattr(parent, proj)
                lin = lin.base if isinstance(lin, RoutedLoRALinear) else lin
                a = torch.empty(self.r, lin.in_features, dtype=torch.float32)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)  # PEFT default init of lora_A
                b = torch.zeros(lin.out_features, self.r, dtype=torch.float32)
                self.weights[module_key(i, proj)] = (nn.Parameter(a.to(device)), nn.Parameter(b.to(device)))

    def parameters(self) -> list[nn.Parameter]:
        return [p for ab in self.weights.values() for p in ab]

    # ---------------------------------------------------------------- export (PEFT format)

    def state_dict_peft(self, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        sd = {}
        for key, (a, b) in self.weights.items():
            sd[f"base_model.model.model.{key}.lora_A.weight"] = a.detach().to("cpu", dtype).contiguous()
            sd[f"base_model.model.model.{key}.lora_B.weight"] = b.detach().to("cpu", dtype).contiguous()
        return sd

    def config_json(self, base_model: str) -> bytes:
        from peft import LoraConfig

        cfg = LoraConfig(r=self.r, lora_alpha=self.alpha, lora_dropout=0.0, target_modules=list(self.targets),
                         bias="none", task_type="CAUSAL_LM", base_model_name_or_path=base_model)
        with tempfile.TemporaryDirectory() as d:  # PEFT's own serialisation (sets become lists, etc.)
            cfg.save_pretrained(d)
            with open(os.path.join(d, "adapter_config.json"), "rb") as f:
                raw = f.read()
        json.loads(raw)
        return raw

    def safetensors_bytes(self, dtype: torch.dtype = torch.float16) -> bytes:
        """fp16 by default: half the tar size (the harness downloads adapters inside its polling loop);
        PEFT upcasts adapter weights on load. Training keeps fp32 masters."""
        from safetensors.torch import save

        return save(self.state_dict_peft(dtype), metadata={"format": "pt"})
