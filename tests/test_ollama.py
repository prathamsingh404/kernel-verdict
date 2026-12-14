"""Control-flow tests. These responses are never used for GPU measurements."""


import pytest

from kernelverdict import ollama_client as client


@pytest.fixture
def server(monkeypatch):
    record = {
        "loaded": False,
        "payloads": [],
        "remote": False,
        "answer": '{"choice":"a"}',
    }
    tag = {"name": "test", "digest": "1" * 64, "details": {}}

    def request(endpoint, payload=None):
        if endpoint == "version":
            return {"version": "test"}
        if endpoint == "tags":
            return {"models": [tag]}
        if endpoint == "show":
            return {
                "model_info": {"architecture": "local"},
                "remote_host": record["remote"],
            }
        if endpoint == "ps":
            return {
                "models": [{**tag, "size": 12, "size_vram": 8}]
                if record["loaded"]
                else []
            }
        assert endpoint == "generate"
        record["payloads"].append(payload)
        if payload["keep_alive"] == 0:
            record["loaded"] = False
            return {"done_reason": "unload"}
        record["loaded"] = True
        return {
            "done": True,
            "model": "test",
            "done_reason": "stop",
            "eval_count": 2,
            "prompt_eval_count": 6,
            "total_duration": 5,
            "load_duration": 2,
            "eval_duration": 1,
            "prompt_eval_duration": 2,
            "response": record["answer"],
        }

    monkeypatch.setattr(client, "request", request)
    return record


def test_one_real_choice_required(server):
    result = client.rank("test", ["a", "b"], "workload", 1)
    assert result["order"] == ["a"] and not server["loaded"]
    assert result["calls"][0]["request"]["format"]["properties"]["choice"]["enum"] == [
        "a",
        "b",
    ]
    assert result["idle_after"] and result["calls"][0]["size_vram"] == 8


@pytest.mark.parametrize(
    "answer", ['{"choice":"c"}', '{"choice":"a","eval":"1"}', "[]", "invalid"]
)
def test_cleanup_after_invalid_output(server, answer):
    server["answer"] = answer
    with pytest.raises(ValueError):
        client.rank("test", ["a", "b"], "workload", 1)
    assert not server["loaded"] and server["payloads"][-1]["keep_alive"] == 0


def test_duplicate_generation_rejected(server):
    with pytest.raises(ValueError):
        client.rank("test", ["a", "b"], "workload", 2)
    assert server["payloads"][1]["format"]["properties"]["choice"]["enum"] == ["b"]
    assert not server["loaded"]


def test_untouched_busy_or_remote(server):
    server["loaded"] = True
    with pytest.raises(RuntimeError):
        client.rank("test", ["a"], "workload", 1)
    assert server["loaded"]
    server.update(loaded=False, remote=True)
    for model in ["test", "absent", "example-cloud"]:
        with pytest.raises(ValueError):
            client.rank(model, ["a"], "workload", 1)
    assert not server["payloads"]


def test_fixed_local_transport():
    with pytest.raises(ValueError):
        client.request("https://example.com")
    with pytest.raises(ValueError):
        client.NoRedirect().redirect_request(None)
    with pytest.raises(ValueError):
        client.propose("network", model="x")
    with pytest.raises(ValueError):
        client.rank("test", ["a", "a"], "workload", 1)
