from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.llm import GenerationResult
from app.main import create_app


class FakeEngine:
    target_name = "target-model"
    draft_name = "draft-model"
    context_length = 1024
    draft_model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["max_tokens"] == 500:
            raise ValueError("too long")
        return GenerationResult(
            text=" world",
            tokens_generated=1,
            generation_time_ms=12,
            speculative_tokens_drafted=10,
            speculative_tokens_accepted=7,
            kv_cache=kwargs["use_kv_cache"],
        )


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine=engine)) as client:
        yield client


def test_generate_passes_options_and_reports_stats(client, engine):
    response = client.post(
        "/api/generate",
        json={
            "prompt": "Hello",
            "max_tokens": 5,
            "temperature": 0,
            "use_speculative": False,
            "use_kv_cache": False,
            "use_prompt_lookup": True,
        },
    )
    assert response.status_code == 200
    assert engine.calls == [
        {
            "prompt": "Hello",
            "max_tokens": 5,
            "temperature": 0,
            "use_speculative": False,
            "use_kv_cache": False,
            "use_prompt_lookup": True,
        }
    ]
    assert response.json() == {
        "text": " world",
        "tokens_generated": 1,
        "generation_time_ms": 12,
        "optimization_stats": {
            "speculative_tokens_drafted": 10,
            "speculative_tokens_accepted": 7,
            "speculative_tokens_rejected": 3,
            "kv_cache": False,
        },
    }


def test_generate_defaults(client, engine):
    assert client.post("/api/generate", json={"prompt": "Hi"}).status_code == 200
    assert engine.calls[0]["use_speculative"] is True
    assert engine.calls[0]["use_kv_cache"] is True
    assert engine.calls[0]["use_prompt_lookup"] is False


@pytest.mark.parametrize(
    "body",
    [{"prompt": ""}, {"prompt": "Hi", "temperature": 3}, {"prompt": "Hi", "max_tokens": 0}],
)
def test_generate_rejects_invalid_requests(client, body):
    assert client.post("/api/generate", json=body).status_code == 422


def test_generate_reports_engine_errors_as_bad_request(client):
    response = client.post("/api/generate", json={"prompt": "Hi", "max_tokens": 500})
    assert response.status_code == 400
    assert response.json()["detail"] == "too long"


def test_models_lists_loaded_models(client):
    models = client.get("/api/models").json()["models"]
    assert [(m["id"], m["role"]) for m in models] == [("target-model", "target"), ("draft-model", "draft")]
