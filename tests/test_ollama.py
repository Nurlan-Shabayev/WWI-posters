"""The Ollama provider, with a fake local server."""

import json

import pytest
from conftest import POSTERS, fake_record

from posters import config, extract
from posters.llm import LLMError, OllamaLLM, default_llm, inline_refs
from posters.schema import PosterRecord


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


class FakeOllama:
    def __init__(self, status=200, reply=None):
        self.bodies, self.status, self.reply = [], status, reply

    def post(self, url, json=None, timeout=None):
        self.bodies.append(json)
        assert url.endswith("/api/chat")
        content = self.reply or fake_record(POSTERS[0][2]).model_dump_json()
        return FakeResp(
            self.status,
            {"message": {"content": content}, "prompt_eval_count": 900, "eval_count": 300},
            text="not found",
        )


def test_schema_has_no_refs_left():
    flat = inline_refs(PosterRecord.model_json_schema())
    assert "$defs" not in json.dumps(flat) and "$ref" not in json.dumps(flat)
    assert "recruitment" in flat["properties"]["poster_type"]["enum"]


def test_request_shape_and_parsing(root):
    server = FakeOllama()
    llm = OllamaLLM(model="qwen3-vl:4b", session=server, cache=False)
    rec = llm.json("Read this poster", PosterRecord, image=b"\xff\xd8jpeg", system="You are an archivist")
    assert rec.title == "Enlist now"
    body = server.bodies[0]
    assert body["model"] == "qwen3-vl:4b" and body["stream"] is False and body["think"] is False
    assert body["messages"][0]["role"] == "system" and body["messages"][1]["images"]
    assert body["format"]["type"] == "object" and "schema" in body["messages"][1]["content"]
    log = [json.loads(x) for x in config.USAGE_FILE.read_text().splitlines()]
    assert log[0]["tokens_in"] == 900 and log[0]["model"] == "qwen3-vl:4b"


def test_gemma_gets_no_think_flag(root):
    server = FakeOllama(reply="hello")
    OllamaLLM(model="gemma3:4b", session=server, cache=False).text("hi")
    assert "think" not in server.bodies[0] and "format" not in server.bodies[0]


def test_missing_model_says_how_to_pull(root):
    with pytest.raises(LLMError, match="ollama pull qwen3-vl:4b"):
        OllamaLLM(model="qwen3-vl:4b", session=FakeOllama(status=404), cache=False).text("hi")


def test_extract_with_ollama_uses_smaller_images(downloaded, monkeypatch):
    sizes = []
    real = extract.image_bytes

    def spy(path, max_side=1600):
        sizes.append(max_side)
        return real(path, max_side)

    monkeypatch.setattr(extract, "image_bytes", spy)
    out = extract.run(OllamaLLM(session=FakeOllama(), cache=False), limit=2)
    assert out == {"done": 2, "failed": 0} and sizes == [1024, 1024]


def test_default_llm_picks_provider():
    assert isinstance(default_llm("ollama"), OllamaLLM)
    with pytest.raises(LLMError):
        default_llm("nope")


def test_pacing_from_command_line():
    from argparse import Namespace

    from posters.llm import llm_from_args

    assert llm_from_args(Namespace(provider="ollama", model=None, rpm=None)).min_interval == 0
    assert llm_from_args(Namespace(provider="ollama", model=None, rpm=12)).min_interval == 5
