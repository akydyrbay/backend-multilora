"""Validation of POST /v1/jobs. Structure and types only: a value outside the scenario ranges is still a valid job
(rejecting a real job would leave it undelivered). Only absurd values that cannot train are refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .engine.data import BadExample, to_messages
from .engine.lora import ALL_TARGETS

TIERS = ("fast", "batch")
MAX_EXAMPLES = 100_000


class BadRequest(ValueError):
    pass


@dataclass
class JobRequest:
    tier: str
    r: int
    alpha: float
    targets: list[str]
    lr: float
    epochs: int
    batch_size: int
    max_len: int
    seed: int
    examples: list[dict]


def _int(v, name: str, lo: int, hi: float) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"{name} must be an integer")
    if isinstance(v, float) and (not math.isfinite(v) or v != int(v)):
        raise BadRequest(f"{name} must be an integer")
    v = int(v)
    if not lo <= v <= hi:
        raise BadRequest(f"{name} out of range")
    return v


def _num(v, name: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise BadRequest(f"{name} must be a number")
    v = float(v)
    if not lo < v <= hi:
        raise BadRequest(f"{name} out of range")
    return v


def _obj(body: dict, name: str) -> dict:
    v = body.get(name)
    if not isinstance(v, dict):
        raise BadRequest(f"{name} must be an object")
    return v


def parse(body) -> JobRequest:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    tier = body.get("tier")
    if tier not in TIERS:
        raise BadRequest("tier must be fast or batch")
    lora, train = _obj(body, "lora"), _obj(body, "train")

    r = _int(lora.get("r"), "lora.r", 1, 1024)
    alpha = _num(lora.get("alpha", 2 * r), "lora.alpha", 0.0, 1e6)
    targets = lora.get("targets")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
        raise BadRequest("lora.targets must be a non-empty list of module names")
    if any(t not in ALL_TARGETS for t in targets):
        raise BadRequest("lora.targets has an unknown module")

    lr = _num(train.get("lr"), "train.lr", 0.0, 1.0)
    epochs = _int(train.get("epochs"), "train.epochs", 1, 1000)
    batch_size = _int(train.get("batch_size"), "train.batch_size", 1, 1 << 20)
    max_len = _int(train.get("max_len"), "train.max_len", 2, 1 << 16)
    seed = _int(train.get("seed"), "train.seed", -(1 << 63), (1 << 64) - 1)

    examples = body.get("examples")
    if not isinstance(examples, list) or not examples or len(examples) > MAX_EXAMPLES:
        raise BadRequest("examples must be a non-empty list")
    for e in examples:
        try:
            to_messages(e)  # the same formatting the trainer uses: a row it cannot format is a bad job
        except BadExample as exc:
            raise BadRequest(str(exc)) from None
    return JobRequest(tier, r, alpha, [t for t in ALL_TARGETS if t in set(targets)], lr, epochs, batch_size, max_len,
                      seed, examples)
