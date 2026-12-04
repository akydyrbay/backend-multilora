"""Example formatting and loss masks: a thin wrapper over soup-cli 0.78.0, called exactly as the harness calls it
(soup_ref.Fitter.encode): format_to_messages(row, "alpaca") then build_assistant_only_labels(messages, tok, max_length).
"""

from __future__ import annotations

from dataclasses import dataclass

from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels

IGNORE = -100


class BadExample(ValueError):
    """The row cannot be formatted (missing/non-string instruction or output)."""


@dataclass
class Encoded:
    ids: list[int]
    labels: list[int]
    n_targets: int  # answer tokens that count in the loss after the causal shift: labels[1:] != -100


def to_messages(row: dict) -> list[dict]:
    if not isinstance(row, dict):
        raise BadExample("example is not an object")
    m = format_to_messages(row, "alpaca")
    if m is None or not m.get("messages"):
        raise BadExample("example cannot be formatted as alpaca")
    return m["messages"]


def encode(row: dict, tok, max_len: int) -> Encoded:
    out = build_assistant_only_labels(to_messages(row), tok, max_length=max_len)
    ids, labels = list(out["input_ids"]), list(out["labels"])
    return Encoded(ids, labels, sum(1 for x in labels[1:] if x != IGNORE))
