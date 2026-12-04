"""API contract against the real service (workers as processes) on CPU with a tiny random Qwen3."""

import io
import tarfile
import threading
import time

import pytest
from fastapi.testclient import TestClient
from safetensors.torch import load

from service.engine.export import ADAPTER_FILES

ROWS = [{"instruction": f"Question {i}?", "input": "ctx" if i % 2 else "", "output": f"Answer number {i}."}
        for i in range(12)]


def job_body(**kw):
    b = {"job_id": "st-07", "tier": "batch",
         "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
         "train": {"lr": 2e-4, "epochs": 1, "batch_size": 4, "max_len": 64, "seed": 171733784},
         "examples": [dict(r) for r in ROWS]}
    b.update(kw)
    return b


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("SOUP_DEVICES", "cpu,cpu")
    mp.setenv("SOUP_MODEL_FACTORY", "tests.conftest:make_tiny")
    mp.setenv("SOUP_MICRO_TOKENS", "512")
    mp.setenv("SOUP_ADAPTER_DIR", str(tmp_path_factory.mktemp("adapters")))
    from service.main import build

    app, backend, tokpool = build()
    with TestClient(app) as c:
        assert c.get("/v1/stats").status_code == 503  # not started yet
        backend.start()
        tokpool.warm()
        app.state.service["tok_ready"] = True
        t0 = time.time()
        while c.get("/v1/stats").status_code != 200:
            assert time.time() - t0 < 120, c.get("/v1/stats").json()
            time.sleep(0.2)
        yield c
    mp.undo()


def wait_done(c, jid, tok, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/v1/jobs/{jid}", headers={"Authorization": f"Bearer {tok}"}).json()
        if st["status"] == "done":
            return st
        time.sleep(0.1)
    raise AssertionError(f"job {jid} not done: {st}; stats {c.get('/v1/stats').json()}")


def test_post_and_full_lifecycle(client):
    r = client.post("/v1/jobs", json=job_body(train={"lr": 2e-4, "epochs": 2, "batch_size": 4, "max_len": 64,
                                                      "seed": 3}))
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"job_id", "token", "tier", "deadline"} and j["tier"] == "batch"
    assert j["deadline"] > time.time()
    h = {"Authorization": f"Bearer {j['token']}"}
    st = client.get(f"/v1/jobs/{j['job_id']}", headers=h).json()
    assert set(st) == {"status", "done_steps", "total_steps", "loss", "done_at"}
    assert st["total_steps"] == 6 and st["status"] in ("queued", "running", "done")
    st = wait_done(client, j["job_id"], j["token"])
    assert st["done_steps"] == 6 and st["loss"] is not None and st["done_at"] is not None
    a = client.get(f"/v1/jobs/{j['job_id']}/adapter", headers=h)
    assert a.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(a.content)) as tf:
        ms = tf.getmembers()
        assert sorted(m.name for m in ms) == sorted(ADAPTER_FILES) and all(m.isreg() for m in ms)
        sd = load(tf.extractfile("adapter_model.safetensors").read())
    assert len(sd) == 2 * 2 * 2  # 2 layers x (q, v) x (A, B)
    assert all(k.startswith("base_model.model.model.layers.") for k in sd)


def test_adapter_before_ready_is_409(client):
    big = job_body(examples=[dict(r) for r in ROWS] * 8, train={"lr": 1e-4, "epochs": 1, "batch_size": 1,
                                                                 "max_len": 64, "seed": 1})
    j = client.post("/v1/jobs", json=big).json()
    a = client.get(f"/v1/jobs/{j['job_id']}/adapter", headers={"Authorization": f"Bearer {j['token']}"})
    assert a.status_code == 409


def test_auth_failures_are_identical_404(client):
    j1 = client.post("/v1/jobs", json=job_body()).json()
    j2 = client.post("/v1/jobs", json=job_body()).json()
    unknown = client.get("/v1/jobs/no-such-job", headers={"Authorization": f"Bearer {j1['token']}"})
    assert unknown.status_code == 404
    for path in (f"/v1/jobs/{j1['job_id']}", f"/v1/jobs/{j1['job_id']}/adapter"):
        for headers in ({}, {"Authorization": "Bearer " + "0" * 32}, {"Authorization": f"Bearer {j2['token']}"},
                        {"Authorization": j1["token"]}, {"Authorization": "Basic abc"}):
            r = client.get(path, headers=headers)
            assert r.status_code == 404 and r.content == unknown.content, (path, headers, r.status_code)
    assert client.get("/v1/jobs/no-such-job/adapter").content == unknown.content


def test_duplicate_client_job_id_is_a_new_job(client):
    a = client.post("/v1/jobs", json=job_body(job_id="same")).json()
    b = client.post("/v1/jobs", json=job_body(job_id="same")).json()
    assert a["job_id"] != b["job_id"] and a["token"] != b["token"]


@pytest.mark.parametrize("patch", [
    {"tier": "premium"}, {"tier": None},
    {"examples": [{"instruction": "x"}]}, {"examples": []}, {"examples": "rows"}, {"examples": [{"output": "y"}]},
    {"lora": {"r": True, "alpha": 8, "targets": ["q_proj"]}}, {"lora": {"r": 4, "alpha": 8, "targets": ["nope"]}},
    {"lora": {"r": 4, "alpha": 8, "targets": []}}, {"lora": "r16"},
    {"train": {"lr": "fast", "epochs": 1, "batch_size": 4, "max_len": 64, "seed": 1}},
    {"train": {"lr": 2e-4, "epochs": 1.5, "batch_size": 4, "max_len": 64, "seed": 1}},
    {"train": {"lr": 2e-4, "epochs": 1, "batch_size": 0, "max_len": 64, "seed": 1}},
    {"train": {"lr": 2e-4, "epochs": 1, "batch_size": 4, "max_len": 64}},
])
def test_invalid_jobs_are_400(client, patch):
    assert client.post("/v1/jobs", json=job_body(**patch)).status_code == 400


def test_non_json_and_non_object_are_400(client):
    assert client.post("/v1/jobs", content=b"{not json").status_code == 400
    assert client.post("/v1/jobs", json=[1, 2]).status_code == 400


def test_out_of_scenario_values_are_accepted(client):
    body = job_body(lora={"r": 2, "alpha": 3, "targets": ["o_proj"]},
                    train={"lr": 5e-4, "epochs": 1, "batch_size": 32, "max_len": 48, "seed": -5})
    j = client.post("/v1/jobs", json=body)
    assert j.status_code == 200
    wait_done(client, j.json()["job_id"], j.json()["token"])


def test_concurrent_posts(client):
    out, errs = [], []

    def post():
        r = client.post("/v1/jobs", json=job_body(tier="fast"))
        (out if r.status_code == 200 else errs).append(r)

    ts = [threading.Thread(target=post) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len({r.json()["job_id"] for r in out}) == 12
    for r in out:
        wait_done(client, r.json()["job_id"], r.json()["token"], timeout=60)
    s = client.get("/v1/stats").json()
    assert s["ready"] and s["by_status"]["done"] >= 12
