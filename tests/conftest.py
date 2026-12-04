"""CPU fixtures: the real Qwen3 tokenizer and a tiny random Qwen3 (fp32) with the same vocabulary."""

import pytest
import torch

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


def make_tiny(seed: int = 0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).float().eval()
    m.requires_grad_(False)
    return m


@pytest.fixture()
def tiny_factory():
    return make_tiny


ROWS = [
    {"instruction": "Name three primary colors.", "output": "Red, yellow and blue."},
    {"instruction": "Summarize the text.", "input": "The cat sat on the mat all day long.", "output": "A cat rested."},
    {"instruction": "What is 2+2?", "input": "", "output": "4"},
    {"instruction": "Translate to French: good morning", "output": "Bonjour"},
    {"instruction": "Explain gravity briefly.", "output": "Gravity is the attraction between masses. " * 3},
    {"instruction": "List two fruits.", "input": "Pick common ones.", "output": "Apple and banana."},
    {"instruction": "Give a synonym for happy.", "output": "Joyful."},
    {"instruction": "Who wrote Hamlet?", "output": "William Shakespeare wrote Hamlet."},
    {"instruction": "Describe the sea.", "input": "In one sentence.", "output": "Vast, blue and restless."},
    {"instruction": "Count to five.", "output": "1, 2, 3, 4, 5"},
    {"instruction": "What is the capital of Japan?", "output": "Tokyo."},
]


@pytest.fixture()
def rows():
    return [dict(r) for r in ROWS]
