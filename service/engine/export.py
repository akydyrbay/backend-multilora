"""Adapter export: an uncompressed tar with exactly adapter_config.json and adapter_model.safetensors at its root."""

from __future__ import annotations

import io
import tarfile
import time

import torch

from .lora import JobLoRA

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def adapter_tar(lora: JobLoRA, base_model: str, dtype: torch.dtype = torch.float16) -> bytes:
    files = {"adapter_config.json": lora.config_json(base_model),
             "adapter_model.safetensors": lora.safetensors_bytes(dtype)}
    buf = io.BytesIO()
    now = int(time.time())
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name in ADAPTER_FILES:
            data = files[name]
            info = tarfile.TarInfo(name)  # a plain root name: no "./", no directories
            info.size, info.mode, info.mtime, info.type = len(data), 0o644, now, tarfile.REGTYPE
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()
