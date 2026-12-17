import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"

import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "streamlit_app"))
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from notes import fmt_time, notes_markdown, section_label  # noqa: E402

MEETING = {
    "id": 7, "title": "Design review", "status": "done", "style": "detailed", "error": None, "attempts": 1,
    "summary": "The team chose a latex case.", "created_at": "2026-12-17T10:00:00Z", "transcript": "A: hello",
    "sections": [{"idx": 0, "start_sec": 0.0, "end_sec": 600.0, "title": "Materials", "summary": "Compared cases."},
                 {"idx": 1, "start_sec": None, "end_sec": None, "title": "Wrap-up", "summary": "Assigned work."}],
    "decisions": [{"text": "Use a latex case"}],
    "action_items": [{"task": "Build a prototype", "owner": "Ana", "due": "Friday"}, {"task": "Test it", "owner": None, "due": None}],
}


def test_helpers():
    assert fmt_time(75) == "01:15" and fmt_time(3725) == "1:02:05"
    assert section_label(MEETING["sections"][0]) == "00:00 – 10:00" and section_label(MEETING["sections"][1]) == "Section 2"
    md = notes_markdown(MEETING)
    assert "# Design review" in md and "- Use a latex case" in md and "Build a prototype (Ana), due Friday" in md and "- Test it\n" in md + "\n"


class FakeBackend:
    def __init__(self, healthy=True):
        self.healthy, self.calls = healthy, []

    def __call__(self, method, url, **kw):
        path = url.split("8000", 1)[1]
        self.calls.append((method, path, kw))
        req = httpx.Request(method, url)
        if not self.healthy:
            raise httpx.ConnectError("down", request=req)
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=req)
        if path == "/meetings" and method == "GET":
            return httpx.Response(200, json=[MEETING], request=req)
        if path == "/meetings" and method == "POST":
            return httpx.Response(202, json={"id": 7, "title": "x", "status": "queued", "style": "concise", "error": None, "attempts": 0}, request=req)
        if path == "/meetings/7/status":
            return httpx.Response(200, json={"id": 7, "status": "done"}, request=req)
        if path == "/meetings/7":
            return httpx.Response(200, json=MEETING, request=req)
        return httpx.Response(404, json={"detail": "nope"}, request=req)


def run_app(monkeypatch, backend):
    monkeypatch.setattr(httpx, "request", backend)
    return AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=30).run()


def test_app_shows_brief_after_choosing_a_recent_meeting(monkeypatch):
    at = run_app(monkeypatch, FakeBackend())
    assert not at.exception
    assert any("Backend connected" in s.value for s in at.success)
    at.button(key="open7").click().run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["2", "1", "2"]
    assert any("latex case" in i.value for i in at.info)


def test_app_submits_pasted_transcript(monkeypatch):
    backend = FakeBackend()
    at = run_app(monkeypatch, backend)
    at.radio[0].set_value("Paste a transcript").run()
    at.text_area[0].set_value("Ana: let's use latex.").run()
    at.selectbox[0].set_value("Executive brief").run()
    next(b for b in at.button if b.label == "Generate notes").click().run()
    assert not at.exception
    post = next(c for c in backend.calls if c[0] == "POST")
    assert post[2]["data"]["style"] == "executive" and post[2]["data"]["transcript"].startswith("Ana")


def test_app_reports_unreachable_backend(monkeypatch):
    at = run_app(monkeypatch, FakeBackend(healthy=False))
    assert not at.exception
    assert any("Backend not reachable" in e.value for e in at.error)
