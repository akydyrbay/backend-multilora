"""Our trainer == an independent PEFT + torch reference on a tiny fp32 Qwen3, and the export loads with PEFT."""

import io
import json
import tarfile

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict

from service.engine.data import IGNORE, encode
from service.engine.export import ADAPTER_FILES, adapter_tar
from service.engine.model import prepare
from service.engine.step import Engine, JobState, TrainSpec

SPEC = TrainSpec(r=8, alpha=16, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 lr=2e-4, epochs=2, batch_size=4, max_len=96, seed=7)


def peft_loss(pm, encs, pad_id):
    """The harness's way: pad, full logits, CE over labels[1:] != -100, mean per answer token."""
    L = max(len(e.ids) for e in encs)
    ids = torch.full((len(encs), L), pad_id)
    att = torch.zeros((len(encs), L), dtype=torch.long)
    lab = torch.full((len(encs), L), IGNORE)
    for i, e in enumerate(encs):
        ids[i, :len(e.ids)], att[i, :len(e.ids)], lab[i, :len(e.ids)] = torch.tensor(e.ids), 1, torch.tensor(e.labels)
    lg = pm(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    t = lab[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), ignore_index=IGNORE, reduction="sum") / (
        t != IGNORE).sum()


def ours(tok, rows, tiny_factory, spec=SPEC, micro_tokens=200):
    model = tiny_factory(0)
    eng = Engine(model, prepare(model), "cpu", micro_tokens=micro_tokens, ce_chunk=16, pad_id=tok.pad_token_id)
    job = JobState("j", spec, [encode(r, tok, spec.max_len) for r in rows], model, "cpu")
    return eng, job


def test_training_matches_peft_reference(tok, rows, tiny_factory):
    eng, job = ours(tok, rows, tiny_factory)
    init = job.lora.state_dict_peft()

    pm = get_peft_model(tiny_factory(0), LoraConfig(r=SPEC.r, lora_alpha=SPEC.alpha, lora_dropout=0.0,
                                                    target_modules=SPEC.targets))
    res = set_peft_model_state_dict(pm, init)
    assert not res.unexpected_keys
    params = [p for p in pm.parameters() if p.requires_grad]
    assert len(params) == len(job.params)
    opt = torch.optim.AdamW(params, lr=SPEC.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    while not job.finished:
        step_rows = job.current_rows()
        eng.step([job])
        opt.zero_grad()
        loss = peft_loss(pm, step_rows, tok.pad_token_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        assert abs(job.last_loss - float(loss)) < 2e-5
    assert job.done_steps == job.total_steps == 6

    ref = {k.replace(".default", ""): v for k, v in pm.state_dict().items() if "lora_" in k}
    got = job.lora.state_dict_peft()
    assert set(got) == set(ref)
    worst = max(float((got[k] - ref[k]).abs().max()) for k in got)
    assert worst < 1e-5, worst


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5), (torch.float16, 1e-3)])
def test_export_loads_with_peft(tok, rows, tiny_factory, tmp_path, dtype, tol):
    eng, job = ours(tok, rows, tiny_factory)
    while not job.finished:
        eng.step([job])
    data = adapter_tar(job.lora, "Qwen/Qwen3-0.6B", dtype)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        members = {m.name: m for m in tf.getmembers()}
        assert set(members) == set(ADAPTER_FILES) and all(m.isreg() for m in members.values())
        tf.extractall(tmp_path, filter="data")
    cfg = json.loads((tmp_path / "adapter_config.json").read_text())
    assert cfg["r"] == SPEC.r and cfg["lora_alpha"] == SPEC.alpha and cfg["lora_dropout"] == 0.0
    assert sorted(cfg["target_modules"]) == sorted(SPEC.targets)

    pm = PeftModel.from_pretrained(tiny_factory(0), str(tmp_path)).eval()
    encs = [encode(r, tok, SPEC.max_len) for r in rows]
    with torch.no_grad():
        theirs = float(peft_loss(pm, encs, tok.pad_token_id))
    mine = eng.eval_loss(job.lora, encs)
    assert abs(theirs - mine) < tol, (theirs, mine)
    base_only = tiny_factory(0)
    with torch.no_grad():
        assert abs(float(peft_loss(base_only, encs, tok.pad_token_id)) - theirs) > 1e-4  # the adapter does something
