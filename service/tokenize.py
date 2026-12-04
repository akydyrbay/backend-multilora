"""Tokenization off the event loop: a small process pool, each process with its own tokenizer."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

from .engine.data import Encoded, encode

_tok = None


def _init(model_path: str) -> None:
    global _tok
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(model_path)


def _encode_all(examples: list[dict], max_len: int) -> list[Encoded]:
    return [encode(e, _tok, max_len) for e in examples]


class TokenizerPool:
    def __init__(self, model_path: str, workers: int = 2) -> None:
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                        initargs=(model_path,))

    def warm(self) -> None:
        for f in [self.pool.submit(_encode_all, [{"instruction": "hi", "output": "hello"}], 32)
                  for _ in range(self.pool._max_workers)]:
            f.result()

    def submit(self, examples: list[dict], max_len: int):
        return self.pool.submit(_encode_all, examples, max_len)
