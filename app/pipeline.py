"""Background job: transcribe -> summarize -> store, with status tracking and retries."""
import logging
import time

from . import transcribe, summarize
from .config import settings
from .db import SessionLocal
from .models import Meeting, Decision, ActionItem

log = logging.getLogger(__name__)


def _set(db, meeting, **fields):
    for k, v in fields.items():
        setattr(meeting, k, v)
    db.commit()


def store_extraction(db, meeting: Meeting, result: summarize.Extraction):
    meeting.summary = result.summary
    meeting.decisions = [Decision(text=d) for d in result.decisions]
    meeting.action_items = [ActionItem(task=a.task, owner=a.owner, due=a.due) for a in result.action_items]


def process_meeting(meeting_id: int, backoff: float = 2.0):
    db = SessionLocal()
    try:
        meeting = db.get(Meeting, meeting_id)
        for attempt in range(1, settings.max_retries + 1):
            try:
                _set(db, meeting, attempts=attempt, error=None)
                if not meeting.transcript:  # skip transcription for text uploads / retries
                    _set(db, meeting, status="transcribing")
                    _set(db, meeting, transcript=transcribe.transcribe_file(
                        f"{settings.upload_dir}/{meeting.filename}"))
                _set(db, meeting, status="summarizing")
                store_extraction(db, meeting, summarize.extract(meeting.transcript))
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
