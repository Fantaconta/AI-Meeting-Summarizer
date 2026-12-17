import shutil
import uuid
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from . import pipeline, summarize
from .config import settings
from .db import Base, engine, get_db
from .models import ActionItem, Meeting
from .schemas import MeetingResult, MeetingStatus

app = FastAPI(title="AI Meeting Summarizer")


@app.on_event("startup")
def startup():
    Base.metadata.create_all(engine)
    Path(settings.upload_dir).mkdir(exist_ok=True)


@app.get("/health")
def health():
    """Liveness check used by the Streamlit app and for monitoring."""
    return {"status": "ok"}


@app.post("/meetings", response_model=MeetingStatus, status_code=202)
def upload_meeting(
    background: BackgroundTasks,
    title: str = Form(...),
    audio: UploadFile | None = File(None),
    transcript: str | None = Form(None),
    style: str = Form("concise"),
    db: Session = Depends(get_db),
):
    """Upload a meeting recording (video or audio) OR paste a transcript. Processing runs in the background."""
    if style not in summarize.STYLES:
        raise HTTPException(422, f"style must be one of {sorted(summarize.STYLES)}")
    if not audio and not transcript:
        raise HTTPException(422, "Provide an audio file or a transcript")
    meeting = Meeting(title=title, transcript=transcript, style=style)
    if audio:
        name = f"{uuid.uuid4().hex}_{Path(audio.filename or 'audio').name}"
        with open(Path(settings.upload_dir) / name, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        meeting.filename = name
    db.add(meeting)
    db.commit()
    background.add_task(pipeline.process_meeting, meeting.id)
    return meeting


@app.get("/meetings/{meeting_id}/status", response_model=MeetingStatus)
def get_status(meeting_id: int, db: Session = Depends(get_db)):
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(404, "Meeting not found")
    return meeting


@app.get("/meetings/{meeting_id}", response_model=MeetingResult)
def get_meeting(meeting_id: int, db: Session = Depends(get_db)):
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(404, "Meeting not found")
    return meeting


@app.get("/meetings", response_model=list[MeetingResult])
def search_meetings(q: str | None = None, owner: str | None = None, db: Session = Depends(get_db)):
    """Search by text in summary/transcript, or by action-item owner."""
    stmt = select(Meeting).order_by(Meeting.created_at.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Meeting.summary.ilike(like), Meeting.transcript.ilike(like), Meeting.title.ilike(like)))
    if owner:
        stmt = stmt.join(ActionItem).where(ActionItem.owner.ilike(f"%{owner}%")).distinct()
    return db.scalars(stmt).all()


@app.post("/meetings/{meeting_id}/retry", response_model=MeetingStatus, status_code=202)
def retry(meeting_id: int, background: BackgroundTasks, db: Session = Depends(get_db)):
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(404, "Meeting not found")
    if meeting.status != "failed":
        raise HTTPException(409, "Only failed meetings can be retried")
    meeting.status, meeting.error = "queued", None
    db.commit()
    background.add_task(pipeline.process_meeting, meeting.id)
    return meeting


# Web front end (app/static/index.html), served at "/". Mounted last so API routes win.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
