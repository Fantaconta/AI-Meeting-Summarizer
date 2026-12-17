import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"

import json

import pytest
from fastapi.testclient import TestClient

from app import pipeline, summarize, transcribe
from app.main import app
from eval.evaluate import score_meeting

SECTION = {
    "title": "Release planning", "summary": "Release moved to Monday.",
    "decisions": ["Move release to Monday"],
    "action_items": [{"task": "Fix login bug", "owner": "Ben", "due": "Thursday"}],
}


def fake_chat(system, user):
    if system.startswith("You merge"):
        return json.dumps({"summary": "Whole meeting."})
    return json.dumps(SECTION)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(summarize, "_chat", fake_chat)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    with TestClient(app) as c:
        yield c


def test_paste_transcript_and_fetch(client):
    r = client.post("/meetings", data={"title": "Standup", "transcript": "Ben fixes login.", "style": "executive"})
    assert r.status_code == 202 and r.json()["style"] == "executive"
    mid = r.json()["id"]
    assert client.get(f"/meetings/{mid}/status").json()["status"] == "done"
    body = client.get(f"/meetings/{mid}").json()
    assert body["decisions"][0]["text"] == "Move release to Monday"
    assert body["action_items"][0]["owner"] == "Ben"
    assert body["sections"][0]["title"] == "Release planning"
    assert client.get("/meetings", params={"owner": "ben"}).json()[0]["id"] == mid
    assert client.get("/meetings", params={"owner": "en"}).json()[0]["id"] == mid  # partial match


def test_video_upload_is_chunked_into_timed_sections(client, monkeypatch):
    monkeypatch.setattr(transcribe, "transcribe_chunks", lambda path: [(0.0, 600.0, "first part"), (600.0, 1260.0, "second part")])
    r = client.post("/meetings", data={"title": "Recording"}, files={"audio": ("meeting.mp4", b"not really video", "video/mp4")})
    assert r.status_code == 202
    body = client.get(f"/meetings/{r.json()['id']}").json()
    assert body["status"] == "done" and body["summary"] == "Whole meeting."
    assert [(s["start_sec"], s["end_sec"]) for s in body["sections"]] == [(0.0, 600.0), (600.0, 1260.0)]
    assert len(body["decisions"]) == 1 and len(body["action_items"]) == 1  # deduplicated across sections
    assert body["transcript"] == "first part\n\nsecond part"


def test_requires_input_and_valid_style(client):
    assert client.post("/meetings", data={"title": "x"}).status_code == 422
    assert client.post("/meetings", data={"title": "x", "transcript": "t", "style": "weird"}).status_code == 422


def test_failure_then_retry(client, monkeypatch):
    def boom(system, user):
        raise RuntimeError("llm down")
    monkeypatch.setattr(summarize, "_chat", boom)
    mid = client.post("/meetings", data={"title": "x", "transcript": "t"}).json()["id"]
    st = client.get(f"/meetings/{mid}/status").json()
    assert st["status"] == "failed" and st["attempts"] == 3 and "llm down" in st["error"]
    monkeypatch.setattr(summarize, "_chat", fake_chat)
    assert client.post(f"/meetings/{mid}/retry").status_code == 202
    assert client.get(f"/meetings/{mid}/status").json()["status"] == "done"
    assert len(client.get(f"/meetings/{mid}").json()["sections"]) == 1  # not duplicated by the retry


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<title>" in r.text
    assert client.get("/meetings").status_code == 200  # API routes still win over the static mount


def test_parse_extraction_handles_fenced_json():
    out = summarize.parse_extraction('```json\n{"summary": "s", "action_items": [{"task": "t"}]}\n```')
    assert out.action_items[0].owner is None


def test_long_transcript_is_chunked_and_merged(monkeypatch):
    from app.config import settings
    calls = []

    def chat(system, user):
        calls.append(system)
        if system == summarize.MERGE_SYSTEM:
            return '{"summary": "Whole meeting."}'
        return '{"summary": "part", "decisions": ["Ship Monday"], "action_items": [{"task": "Fix bug", "owner": "Ben"}]}'

    monkeypatch.setattr(summarize, "_chat", chat)
    monkeypatch.setattr(settings, "llm_chunk_words", 5)
    out = summarize.extract("a b c d e\nf g h i j\nk l m n o")
    assert len(calls) == 4 and out.summary == "Whole meeting."
    assert len(out.decisions) == 1 and len(out.action_items) == 1


def test_scoring():
    pred = {"summary": "release moved to monday", "action_items": [{"task": "Fix login bug", "owner": "Ben"}]}
    ref = {"summary": "release moved to monday", "action_items": [{"task": "Fix the login bug", "owner": "Ben"}, {"task": "Email customers", "owner": "Carla"}]}
    s = score_meeting(pred, ref)
    assert s["summary_f1"] == 1.0 and s["action_recall"] == 0.5 and s["owner_accuracy"] == 1.0


def test_scoring_decisions_without_owners():
    pred = {"summary": "x", "decisions": ["The remote will use a kinetic battery"], "action_items": [{"task": "Build a clay prototype", "owner": "Ben"}]}
    ref = {"summary": "x", "decisions": ["The remote will use a kinetic battery.", "The remote will have a latex case."],
           "action_items": [{"task": "Two members will build a prototype using modeling clay"}]}
    s = score_meeting(pred, ref)
    assert s["decision_recall"] == 0.5 and s["owner_accuracy"] is None and s["action_recall"] == 1.0


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
