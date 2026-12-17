import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"

from pathlib import Path

import httpx
import pytest

from app import groq_client, transcribe
from app.config import settings

ROOT = Path(__file__).resolve().parent.parent


def reply(json_body, status=200, headers=None):
    return httpx.Response(status, json=json_body, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-key")
    monkeypatch.setattr(groq_client.time, "sleep", lambda s: None)


def test_chat_sends_json_mode_request(monkeypatch):
    seen = {}

    def fake_post(url, **kw):
        seen.update(url=url, **kw)
        return reply({"choices": [{"message": {"content": '{"summary": "ok"}'}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert groq_client.chat("sys", "hello") == '{"summary": "ok"}'
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["json"]["model"] == settings.groq_model
    assert seen["json"]["response_format"] == {"type": "json_object"}
    assert seen["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_rate_limit_is_retried(monkeypatch):
    answers = [reply({}, 429, {"retry-after": "2"}), reply({"choices": [{"message": {"content": "{}"}}]})]
    monkeypatch.setattr(httpx, "post", lambda url, **kw: answers.pop(0))
    assert groq_client.chat("s", "u") == "{}" and not answers


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        groq_client.chat("s", "u")


def test_http_error_is_raised(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply({"error": "bad"}, 401))
    with pytest.raises(httpx.HTTPStatusError):
        groq_client.chat("s", "u")


def test_transcribe_audio_posts_file_and_model(monkeypatch, tmp_path):
    f = tmp_path / "a.mp3"
    f.write_bytes(b"audio")
    seen = {}

    def fake_post(url, **kw):
        seen.update(url=url, **kw)
        return reply({"text": " hello there ", "duration": 12.5})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert groq_client.transcribe_audio(str(f)) == (12.5, "hello there")
    assert seen["url"].endswith("/audio/transcriptions") and seen["data"]["model"] == settings.groq_whisper_model


def test_recording_is_chunked_with_ffmpeg_and_timed(monkeypatch):
    sample = ROOT / "samples" / "ES2011a.mp3"
    if not sample.exists():
        pytest.skip("sample recording not present")
    monkeypatch.setattr(settings, "chunk_seconds", 600)  # the 18.6 min sample -> 2 chunks
    texts = iter(["first chunk text", "second chunk text"])
    monkeypatch.setattr(groq_client, "transcribe_audio", lambda path: (600.0 if "0000" in path else 516.0, next(texts)))
    out = transcribe.transcribe_chunks(str(sample))
    assert [(a, b) for a, b, _ in out] == [(0.0, 600.0), (600.0, 1116.0)]
    assert [t for *_, t in out] == ["first chunk text", "second chunk text"]
