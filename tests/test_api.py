import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"

import pytest
from fastapi.testclient import TestClient

from app import summarize, pipeline
from app.main import app
from eval.evaluate import score_meeting


FAKE = summarize.Extraction(
    summary="Release moved.",
    decisions=["Move release to Monday"],
    action_items=[{"task": "Fix login bug", "owner": "Ben", "due": "Thursday"}],
)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(summarize, "extract", lambda t: FAKE)
    with TestClient(app) as c:
        yield c


def test_upload_transcript_and_fetch(client):
    r = client.post("/meetings", data={"title": "Standup", "transcript": "Ben fixes login."})
    assert r.status_code == 202
    mid = r.json()["id"]
    assert client.get(f"/meetings/{mid}/status").json()["status"] == "done"
    body = client.get(f"/meetings/{mid}").json()
    assert body["action_items"][0]["owner"] == "Ben"
    assert body["decisions"][0]["text"] == "Move release to Monday"
    assert client.get("/meetings", params={"owner": "ben"}).json()[0]["id"] == mid
    assert client.get("/meetings", params={"owner": "en"}).json()[0]["id"] == mid  # partial match


def test_requires_input(client):
    assert client.post("/meetings", data={"title": "x"}).status_code == 422


def test_failure_then_status_failed(client, monkeypatch):
    def boom(t):
        raise RuntimeError("llm down")
    monkeypatch.setattr(summarize, "extract", boom)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    mid = client.post("/meetings", data={"title": "x", "transcript": "t"}).json()["id"]
    st = client.get(f"/meetings/{mid}/status").json()
    assert st["status"] == "failed" and st["attempts"] == 3 and "llm down" in st["error"]


def test_parse_extraction_handles_fenced_json():
    out = summarize.parse_extraction('```json\n{"summary": "s", "action_items": [{"task": "t"}]}\n```')
    assert out.action_items[0].owner is None


def test_scoring():
    pred = {"summary": "release moved to monday", "action_items": [{"task": "Fix login bug", "owner": "Ben"}]}
    ref = {"summary": "release moved to monday", "action_items": [{"task": "Fix the login bug", "owner": "Ben"}, {"task": "Email customers", "owner": "Carla"}]}
    s = score_meeting(pred, ref)
    assert s["summary_f1"] == 1.0 and s["action_recall"] == 0.5 and s["owner_accuracy"] == 1.0
    assert s["missed_action_items"][0]["owner"] == "Carla"


def test_long_transcript_is_chunked_and_merged(monkeypatch):
    from app.config import settings
    calls = []

    def fake_chat(system, user):
        calls.append(system)
        if system == summarize.MERGE_SYSTEM:
            return '{"summary": "Whole meeting."}'
        return '{"summary": "part", "decisions": ["Ship Monday"], "action_items": [{"task": "Fix bug", "owner": "Ben"}]}'

    monkeypatch.setattr(summarize, "_chat", fake_chat)
    monkeypatch.setattr(settings, "llm_chunk_words", 5)
    out = summarize.extract("a b c d e\nf g h i j\nk l m n o")
    assert len(calls) == 4  # 3 chunks + merge
    assert out.summary == "Whole meeting."
    assert len(out.decisions) == 1 and len(out.action_items) == 1  # deduped


def test_scoring_decisions_without_owners():
    pred = {"summary": "x", "decisions": ["The remote will use a kinetic battery"], "action_items": [{"task": "Build a clay prototype", "owner": "Ben"}]}
    ref = {"summary": "x", "decisions": ["The remote will use a kinetic battery.", "The remote will have a latex case."],
           "action_items": [{"task": "Two members will build a prototype using modeling clay"}]}
    s = score_meeting(pred, ref)
    assert s["decision_recall"] == 0.5 and s["owner_accuracy"] is None and s["action_recall"] == 1.0


def test_gemini_provider_is_default():
    from app.config import settings
    assert settings.llm_provider == "gemini"


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "AI Meeting Summarizer" in r.text
    assert client.get("/meetings").status_code == 200  # API routes still win over the static mount
