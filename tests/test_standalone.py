import os
import sys
from pathlib import Path

os.environ["DATABASE_URL"] = "sqlite:///./test_single.db"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "standalone"))

import pytest
from fastapi.testclient import TestClient

import meeting_summarizer as ms

FAKE = '{"summary": "Release moved.", "decisions": ["Move release to Monday"], "action_items": [{"task": "Fix login bug", "owner": "Ben", "due": "Thursday"}]}'


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(ms, "_gemini", lambda system, user, audio=None: FAKE)
    monkeypatch.setattr(ms.time, "sleep", lambda s: None)
    with TestClient(ms.create_app()) as c:
        yield c
    ms.Base.metadata.drop_all(ms.engine)
    ms.engine.dispose()
    Path("test_single.db").unlink(missing_ok=True)


def test_upload_fetch_and_search(client):
    mid = client.post("/meetings", data={"title": "Standup", "transcript": "Ben fixes login."}).json()["id"]
    assert client.get(f"/meetings/{mid}/status").json()["status"] == "done"
    body = client.get(f"/meetings/{mid}").json()
    assert body["decisions"][0]["text"] == "Move release to Monday"
    assert body["action_items"][0]["owner"] == "Ben"
    assert client.get("/meetings", params={"owner": "ben"}).json()[0]["id"] == mid
    assert client.get("/meetings", params={"q": "released"}).json() == []


def test_retries_then_failed(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("gemini down")
    monkeypatch.setattr(ms, "_gemini", boom)
    mid = client.post("/meetings", data={"title": "x", "transcript": "t"}).json()["id"]
    st = client.get(f"/meetings/{mid}/status").json()
    assert st["status"] == "failed" and st["attempts"] == 3 and "gemini down" in st["error"]
    monkeypatch.setattr(ms, "_gemini", lambda *a, **k: FAKE)
    assert client.post(f"/meetings/{mid}/retry").status_code == 202
    assert client.get(f"/meetings/{mid}/status").json()["status"] == "done"


def test_long_transcript_chunked_and_merged(monkeypatch):
    calls = []

    def fake(system, user, audio=None):
        calls.append(system)
        return '{"summary": "Whole meeting."}' if system == ms.MERGE_SYSTEM else FAKE

    monkeypatch.setattr(ms, "_gemini", fake)
    monkeypatch.setattr(ms, "LLM_CHUNK_WORDS", 5)
    out = ms.extract("a b c d e\nf g h i j")
    assert len(calls) == 3 and out["summary"] == "Whole meeting."
    assert len(out["decisions"]) == 1 and len(out["action_items"]) == 1


def test_parse_handles_fenced_json():
    assert ms._clean(ms.parse_json('```json\n{"summary": "s", "action_items": [{"task": "t"}]}\n```'))["action_items"][0]["owner"] is None


def test_scoring_paraphrase_and_no_owner():
    pred = {"summary": "x", "decisions": ["The remote will use a kinetic battery"], "action_items": [{"task": "Build a clay prototype", "owner": "Ben"}]}
    ref = {"summary": "x", "decisions": ["The remote will use a kinetic battery.", "The remote will have a latex case."],
           "action_items": [{"task": "Two members will build a prototype using modeling clay"}]}
    s = ms.score_meeting(pred, ref)
    assert s["decision_recall"] == 0.5 and s["owner_accuracy"] is None and s["action_recall"] == 1.0


def test_cli_summarize_text_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ms, "_gemini", lambda system, user, audio=None: FAKE)
    f = tmp_path / "m.txt"
    f.write_text("Ben: I'll fix login.")
    out = ms.summarize_path(str(f))
    assert out["transcript"].startswith("Ben") and out["summary"] == "Release moved."
