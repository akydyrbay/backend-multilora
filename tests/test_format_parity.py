"""Formatting and masks equal soup-cli's (called as the harness's soup_ref.Fitter.encode) and have the brief's shape."""

import pytest
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels

from service.engine.data import IGNORE, BadExample, encode, to_messages


@pytest.mark.parametrize("max_len", [16, 64, 512])
def test_equals_harness_encoding(tok, rows, max_len):
    for row in rows:
        ref = build_assistant_only_labels(format_to_messages(row, "alpaca")["messages"], tok, max_length=max_len)
        e = encode(row, tok, max_len)
        assert e.ids == list(ref["input_ids"]) and e.labels == list(ref["labels"])
        assert len(e.ids) <= max_len
        assert e.n_targets == sum(1 for x in e.labels[1:] if x != IGNORE)


def test_user_content(rows):
    assert to_messages(rows[0])[0]["content"] == rows[0]["instruction"]
    assert to_messages(rows[1])[0]["content"] == rows[1]["instruction"] + "\n" + rows[1]["input"]
    assert to_messages(rows[2])[0]["content"] == rows[2]["instruction"]  # empty input


def test_answer_span_shape(tok, rows):
    e = encode(rows[0], tok, 512)
    span = [t for t in e.labels if t != IGNORE]
    text = tok.decode(span)
    assert text.startswith("<|im_start|>assistant") or text.startswith("assistant")
    assert "<think>" in text and "</think>" in text and rows[0]["output"] in text
    assert "<|im_end|>" in text
    first = next(i for i, t in enumerate(e.labels) if t != IGNORE)
    assert rows[0]["instruction"] not in text
    assert all(t == IGNORE for t in e.labels[:first])  # the prompt never counts


@pytest.mark.parametrize("bad", [{"instruction": "x"}, {"output": "y"}, {"instruction": None, "output": "y"}, "row"])
def test_bad_rows(tok, bad):
    with pytest.raises(BadExample):
        encode(bad, tok, 64)
