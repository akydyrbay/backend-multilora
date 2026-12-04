"""Order noise (plan Phase 6): the example order (the job's shuffle seed) must not shift quality systematically.

The harness compares our adapters with the baseline's, which sees the examples in a different order; any order effect
shows up as a quality shift. On a tiny fp32 Qwen3: the same job trained with 3 shuffle seeds must learn (held-out loss
well below the base) and land close together (the spread is small next to the improvement). The same seed twice must
give identical weights (training is deterministic, so a shift can only come from the order itself).
"""

import random

import pytest

from service.engine.data import encode
from service.engine.model import prepare
from service.engine.step import Engine, JobState, TrainSpec

WORDS = "alpha beta gamma delta river stone light cloud seven quiet orange window".split()
SEEDS = (101, 202, 303)


def synth_rows(n, seed):
    rng = random.Random(seed)
    return [{"instruction": "Say words: " + " ".join(rng.choices(WORDS, k=rng.randint(2, 5))),
             "output": " ".join(rng.choices(WORDS[:6], k=rng.randint(4, 10)))} for _ in range(n)]


@pytest.fixture(scope="module")
def setup(tok):
    from tests.conftest import make_tiny

    model = make_tiny(0)
    eng = Engine(model, prepare(model), "cpu", micro_tokens=256, ce_chunk=64, pad_id=tok.pad_token_id)
    train = [encode(r, tok, 64) for r in synth_rows(24, 1)]
    held = [encode(r, tok, 64) for r in synth_rows(8, 2)]
    return model, eng, train, held


def train(setup, seed):
    model, eng, rows, _ = setup
    spec = TrainSpec(r=8, alpha=16, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                             "down_proj"], lr=2e-3, epochs=4, batch_size=4, max_len=64, seed=seed)
    job = JobState(f"s{seed}", spec, rows, model, "cpu")
    while not job.finished:
        eng.step([job])
    return job


def test_same_seed_is_deterministic(setup):
    a, b = train(setup, SEEDS[0]), train(setup, SEEDS[0])
    assert max(float((p - q).abs().max()) for p, q in zip(a.params, b.params)) == 0.0


def test_shuffle_seed_does_not_shift_quality(setup):
    _, eng, _, held = setup
    losses = [eng.eval_loss(train(setup, s).lora, held) for s in SEEDS]
    untrained = JobState("base", TrainSpec(r=8, alpha=16, targets=["q_proj"], lr=0.0, epochs=1, batch_size=1,
                                           max_len=64, seed=0), setup[2], setup[0], "cpu")
    base = eng.eval_loss(untrained.lora, held)  # B = 0: exactly the base model
    gain = base - sum(losses) / len(losses)
    spread = max(losses) - min(losses)
    print(f"base {base:.4f} seeds {[round(x, 4) for x in losses]} gain {gain:.4f} spread {spread:.4f}")
    assert gain > 0.5, "the job must learn for the comparison to mean anything"
    assert spread < 0.1 * gain
