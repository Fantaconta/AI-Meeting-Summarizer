"""Background job: transcribe in chunks -> analyze each section -> store, with status tracking and retries."""
import logging
import time

from . import transcribe, summarize
from .config import settings
from .db import SessionLocal
from .models import ActionItem, Decision, Meeting, Section

log = logging.getLogger(__name__)


def _set(db, meeting, **fields):
    for k, v in fields.items():
        setattr(meeting, k, v)
    db.commit()


def _ensure_sections(db, meeting: Meeting):
    """Create the meeting's sections once (from Whisper chunks, or by splitting a pasted transcript)."""
    if meeting.sections:
        return
    if meeting.transcript:
        pieces = [(None, None, t) for t in summarize.split_transcript(meeting.transcript)]
    else:
        _set(db, meeting, status="transcribing")
        pieces = transcribe.transcribe_chunks(f"{settings.upload_dir}/{meeting.filename}")
        if not pieces:
            raise ValueError("No speech found in the recording")
    meeting.sections = [Section(idx=i, start_sec=a, end_sec=b, text=t) for i, (a, b, t) in enumerate(pieces)]
    if not meeting.transcript:
        meeting.transcript = "\n\n".join(t for _, _, t in pieces)
    db.commit()


def store_analysis(meeting: Meeting, result: summarize.Analysis):
    meeting.summary = result.summary
    for section, out in zip(meeting.sections, result.sections):
        section.title, section.summary = out.title, out.summary
    meeting.decisions = [Decision(text=d) for d in result.decisions]
    meeting.action_items = [ActionItem(task=a.task, owner=a.owner, due=a.due) for a in result.action_items]


def process_meeting(meeting_id: int, backoff: float = 2.0):
    db = SessionLocal()
    try:
        meeting = db.get(Meeting, meeting_id)
        for attempt in range(1, settings.max_retries + 1):
            try:
                _set(db, meeting, attempts=attempt, error=None)
                _ensure_sections(db, meeting)
                _set(db, meeting, status="summarizing")
                store_analysis(meeting, summarize.analyze([s.text for s in meeting.sections], meeting.style))
                _set(db, meeting, status="done")
                return
            except Exception as exc:  # noqa: BLE001
                db.rollback()
                log.exception("meeting %s attempt %s failed", meeting_id, attempt)
                _set(db, meeting, error=f"{type(exc).__name__}: {exc}")
                if attempt < settings.max_retries:
                    time.sleep(backoff ** attempt)
        _set(db, meeting, status="failed")
    finally:
        db.close()
