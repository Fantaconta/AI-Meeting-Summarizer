"""AI Meeting Summarizer: the whole project in one file, powered by Groq.

Audio/video -> Groq Whisper transcript -> Groq Llama summary / decisions / action items -> PostgreSQL or SQLite,
served by FastAPI with background jobs, status tracking, retries, and an evaluation command.

Setup:   pip install fastapi uvicorn python-multipart sqlalchemy "psycopg[binary]" httpx
         (ffmpeg must be on PATH for audio chunking)
Env:     GROQ_API_KEY     required (https://console.groq.com/keys)
         DATABASE_URL     default sqlite:///meetings.db ; for PostgreSQL use
                          postgresql+psycopg://meetings:meetings@localhost:5432/meetings
         GROQ_MODEL (llama-3.3-70b-versatile), GROQ_WHISPER_MODEL (whisper-large-v3-turbo),
         CHUNK_SECONDS (600), MAX_RETRIES (3)

Run:     python standalone/meeting_summarizer.py serve                 # API at http://localhost:8000/docs
         python standalone/meeting_summarizer.py summarize FILE         # audio, video or .txt; prints result, no server/DB
         python standalone/meeting_summarizer.py eval samples/          # score vs <name>.human.json, writes eval_report.json
"""
import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, ForeignKey, Text, create_engine, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

# ----------------------------------------------------------------------------- config
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///meetings.db")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
GROQ_URL = "https://api.groq.com/openai/v1"
CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "600"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "uploads"))
LLM_CHUNK_WORDS = int(os.environ.get("LLM_CHUNK_WORDS", "2500"))  # longer transcripts are summarized in parts

# ----------------------------------------------------------------------------- database
class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class Meeting(Base):
    __tablename__ = "meetings"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    filename: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, default="queued")  # queued|transcribing|summarizing|done|failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(default=0)
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    decisions: Mapped[list["Decision"]] = relationship(cascade="all, delete-orphan")
    action_items: Mapped[list["ActionItem"]] = relationship(cascade="all, delete-orphan")


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text)


class ActionItem(Base):
    __tablename__ = "action_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id", ondelete="CASCADE"), index=True)
    task: Mapped[str] = mapped_column(Text)
    owner: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    due: Mapped[str | None] = mapped_column(Text, nullable=True)


engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ----------------------------------------------------------------------------- Groq API helper
def _groq(path: str, **kwargs):
    import httpx
    key = os.environ.get("GROQ_API_KEY") or GROQ_API_KEY
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    for attempt in range(3):
        resp = httpx.post(f"{GROQ_URL}{path}", headers={"Authorization": f"Bearer {key}"}, timeout=600, **kwargs)
        if resp.status_code == 429 and attempt < 2:  # rate limited: wait as long as Groq asks (max 30 s), then retry
            time.sleep(min(float(resp.headers.get("retry-after", 5)), 30))
            continue
        resp.raise_for_status()
        return resp.json()


# ----------------------------------------------------------------------------- transcription (Groq Whisper)
def transcribe_file(path: str) -> str:
    """Extract audio with ffmpeg, cut it into chunks, and transcribe each chunk with Groq's hosted Whisper."""
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-vn", "-ar", "16000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k",
             "-f", "segment", "-segment_time", str(CHUNK_SECONDS), str(Path(tmp) / "chunk_%04d.mp3")],
            check=True, capture_output=True,
        )
        for chunk in sorted(Path(tmp).glob("chunk_*.mp3")):
            with open(chunk, "rb") as f:
                body = _groq("/audio/transcriptions", files={"file": (chunk.name, f, "audio/mpeg")},
                             data={"model": GROQ_WHISPER_MODEL, "response_format": "json", "temperature": "0"})
            parts.append(str(body.get("text", "")).strip())
    return "\n".join(p for p in parts if p)


# ----------------------------------------------------------------------------- LLM extraction (Groq Llama)
SYSTEM = """You turn meeting transcripts into structured notes.
Return ONLY a JSON object with this shape:
{"summary": "3-6 sentence summary",
 "decisions": ["each decision that was actually made"],
 "action_items": [{"task": "...", "owner": "person's name or role, or null", "due": "deadline text or null"}]}
Rules: use only information in the transcript; never invent owners or dates (use null);
do not list discussion points as decisions."""
MERGE_SYSTEM = 'You merge partial meeting summaries into one. Return ONLY JSON: {"summary": "3-6 sentence summary of the whole meeting"}.'


def _llm(system: str, user: str) -> str:
    body = _groq("/chat/completions", json={
        "model": GROQ_MODEL, "temperature": 0, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    return body["choices"][0]["message"]["content"]


def parse_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("LLM returned no JSON object")
    return json.loads(match.group(0))


def _clean(data: dict) -> dict:
    return {
        "summary": str(data.get("summary", "")).strip(),
        "decisions": [str(d) for d in data.get("decisions") or []],
        "action_items": [
            {"task": str(a["task"]), "owner": a.get("owner"), "due": a.get("due")}
            for a in data.get("action_items") or [] if isinstance(a, dict) and a.get("task")
        ],
    }


def _split(transcript: str, max_words: int) -> list[str]:
    pieces, cur, count = [], [], 0
    for line in transcript.splitlines() or [transcript]:
        n = len(line.split())
        if cur and count + n > max_words:
            pieces.append("\n".join(cur))
            cur, count = [], 0
        cur.append(line)
        count += n
    if cur:
        pieces.append("\n".join(cur))
    return pieces


def _dedupe(items, key):
    seen, out = set(), []
    for it in items:
        k = key(it).strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out


def extract(transcript: str) -> dict:
    """Transcript -> {"summary", "decisions", "action_items"}; very long transcripts are done in parts."""
    parts = [_clean(parse_json(_llm(SYSTEM, f"Transcript:\n\n{p}"))) for p in _split(transcript, LLM_CHUNK_WORDS)]
    if len(parts) == 1:
        return parts[0]
    joined = "\n".join(f"Part {i + 1}: {p['summary']}" for i, p in enumerate(parts))
    return {
        "summary": str(parse_json(_llm(MERGE_SYSTEM, joined)).get("summary", "")),
        "decisions": _dedupe([d for p in parts for d in p["decisions"]], lambda d: d),
        "action_items": _dedupe([a for p in parts for a in p["action_items"]], lambda a: a["task"]),
    }


# ----------------------------------------------------------------------------- background job
def process_meeting(meeting_id: int, backoff: float = 2.0):
    """Transcribe -> summarize -> store, updating status; up to MAX_RETRIES attempts."""
    db = SessionLocal()

    def save(m, **fields):
        for k, v in fields.items():
            setattr(m, k, v)
        db.commit()

    try:
        m = db.get(Meeting, meeting_id)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                save(m, attempts=attempt, error=None)
                if not m.transcript:
                    save(m, status="transcribing")
                    save(m, transcript=transcribe_file(str(UPLOAD_DIR / m.filename)))
                save(m, status="summarizing")
                result = extract(m.transcript)
                m.summary = result["summary"]
                m.decisions = [Decision(text=d) for d in result["decisions"]]
                m.action_items = [ActionItem(**a) for a in result["action_items"]]
                save(m, status="done")
                return
            except Exception as exc:  # noqa: BLE001
                db.rollback()
                save(m, error=f"{type(exc).__name__}: {exc}")
                if attempt < MAX_RETRIES:
                    time.sleep(backoff ** attempt)
        save(m, status="failed")
    finally:
        db.close()


# ----------------------------------------------------------------------------- API
def create_app():
    from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
    from pydantic import BaseModel, ConfigDict

    class ActionItemRead(BaseModel):
        model_config = ConfigDict(from_attributes=True)
        task: str
        owner: str | None
        due: str | None

    class DecisionRead(BaseModel):
        model_config = ConfigDict(from_attributes=True)
        text: str

    class MeetingStatus(BaseModel):
        model_config = ConfigDict(from_attributes=True)
        id: int
        title: str
        status: str
        error: str | None
        attempts: int

    class MeetingResult(MeetingStatus):
        transcript: str | None
        summary: str | None
        decisions: list[DecisionRead]
        action_items: list[ActionItemRead]
        created_at: datetime

    app = FastAPI(title="AI Meeting Summarizer")

    @app.on_event("startup")
    def startup():
        Base.metadata.create_all(engine)
        UPLOAD_DIR.mkdir(exist_ok=True)

    def find(db: Session, meeting_id: int) -> Meeting:
        m = db.get(Meeting, meeting_id)
        if not m:
            raise HTTPException(404, "Meeting not found")
        return m

    @app.post("/meetings", response_model=MeetingStatus, status_code=202)
    def upload(background: BackgroundTasks, title: str = Form(...), audio: UploadFile | None = File(None),
               transcript: str | None = Form(None), db: Session = Depends(get_db)):
        """Upload an audio file OR paste a transcript. Processing runs in the background."""
        if not audio and not transcript:
            raise HTTPException(422, "Provide an audio file or a transcript")
        m = Meeting(title=title, transcript=transcript)
        if audio:
            name = f"{uuid.uuid4().hex}_{Path(audio.filename or 'audio').name}"
            with open(UPLOAD_DIR / name, "wb") as f:
                shutil.copyfileobj(audio.file, f)
            m.filename = name
        db.add(m)
        db.commit()
        background.add_task(process_meeting, m.id)
        return m

    @app.get("/meetings/{meeting_id}/status", response_model=MeetingStatus)
    def status(meeting_id: int, db: Session = Depends(get_db)):
        return find(db, meeting_id)

    @app.get("/meetings/{meeting_id}", response_model=MeetingResult)
    def result(meeting_id: int, db: Session = Depends(get_db)):
        return find(db, meeting_id)

    @app.get("/meetings", response_model=list[MeetingResult])
    def search(q: str | None = None, owner: str | None = None, db: Session = Depends(get_db)):
        """Search summaries/transcripts by text, or find a person's action items by owner."""
        stmt = select(Meeting).order_by(Meeting.created_at.desc())
        if q:
            like = f"%{q}%"
            stmt = stmt.where(or_(Meeting.summary.ilike(like), Meeting.transcript.ilike(like), Meeting.title.ilike(like)))
        if owner:
            stmt = stmt.join(ActionItem).where(ActionItem.owner.ilike(f"%{owner}%")).distinct()
        return db.scalars(stmt).all()

    @app.post("/meetings/{meeting_id}/retry", response_model=MeetingStatus, status_code=202)
    def retry(meeting_id: int, background: BackgroundTasks, db: Session = Depends(get_db)):
        m = find(db, meeting_id)
        if m.status != "failed":
            raise HTTPException(409, "Only failed meetings can be retried")
        m.status, m.error = "queued", None
        db.commit()
        background.add_task(process_meeting, m.id)
        return m

    return app


try:  # lets `uvicorn --app-dir standalone meeting_summarizer:app` work; the summarize/eval commands don't need FastAPI
    app = create_app()
except ImportError:
    app = None


# ----------------------------------------------------------------------------- evaluation
STOP = set("a an the to of and or will would should be is are was were for on in at by with that this it as we they their our".split())


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def token_f1(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    common = sum(min(p.count(w), r.count(w)) for w in set(p)) if p and r else 0
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def similar(a: str, b: str) -> float:
    """Best of character similarity and content-word containment (robust to paraphrase)."""
    wa, wb = {w for w in tokens(a) if w not in STOP and len(w) > 2}, {w for w in tokens(b) if w not in STOP and len(w) > 2}
    contain = len(wa & wb) / min(len(wa), len(wb)) if wa and wb else 0.0
    return max(difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio(), contain)


def match_items(pred: list[dict], ref: list[dict], threshold: float = 0.5):
    used, matched, misses = set(), [], []
    for r in ref:
        best, best_i = 0.0, None
        for i, p in enumerate(pred):
            s = similar(p["task"], r["task"])
            if i not in used and s > best:
                best, best_i = s, i
        if best_i is not None and best >= threshold:
            used.add(best_i)
            matched.append((pred[best_i], r))
        else:
            misses.append(r)
    return matched, misses, [p for i, p in enumerate(pred) if i not in used]


def score_meeting(pred: dict, ref: dict) -> dict:
    ref_actions = ref.get("action_items", [])
    matched, misses, extras = match_items(pred["action_items"], ref_actions)
    with_owner = [(p, r) for p, r in matched if r.get("owner")]  # AMI references name roles, not people
    owner_ok = sum(1 for p, r in with_owner if (p.get("owner") or "").lower() == r["owner"].lower())
    ref_dec = [{"task": d} for d in ref.get("decisions", [])]
    dec_matched, dec_misses, _ = match_items([{"task": d} for d in pred.get("decisions", [])], ref_dec, 0.4)
    return {
        "summary_f1": round(token_f1(pred["summary"], ref["summary"]), 3),
        "decision_recall": round(len(dec_matched) / len(ref_dec), 3) if ref_dec else None,
        "action_recall": round(len(matched) / len(ref_actions), 3) if ref_actions else None,
        "action_precision": round(len(matched) / len(pred["action_items"]), 3) if pred["action_items"] else None,
        "owner_accuracy": round(owner_ok / len(with_owner), 3) if with_owner else None,
        "missed_decisions": [m["task"] for m in dec_misses],
        "missed_action_items": misses,
        "extra_action_items": extras,
    }


def run_eval(folder: str, out: str = "eval_report.json"):
    """For each <name>.txt with a <name>.human.json next to it: extract, score, record misses."""
    report = {}
    for transcript in sorted(Path(folder).glob("*.txt")):
        ref_path = transcript.with_suffix(".human.json")
        if not ref_path.exists():
            continue
        report[transcript.stem] = score_meeting(extract(transcript.read_text()), json.loads(ref_path.read_text()))
        print(transcript.stem, {k: v for k, v in report[transcript.stem].items() if not k.startswith(("missed", "extra"))})
    Path(out).write_text(json.dumps(report, indent=2))
    scored = [r for r in report.values()]
    if scored:
        for metric in ("summary_f1", "decision_recall", "action_recall", "action_precision"):
            vals = [r[metric] for r in scored if r[metric] is not None]
            if vals:
                print(f"mean {metric}: {sum(vals) / len(vals):.3f}")
    print(f"Report with misses written to {out} ({len(report)} meetings)")


# ----------------------------------------------------------------------------- one-shot summarize (no server / DB)
def summarize_path(path: str) -> dict:
    """Audio or .txt -> result dict, without the server or database."""
    p = Path(path)
    transcript = p.read_text() if p.suffix.lower() == ".txt" else transcribe_file(str(p))
    return {"transcript": transcript, **extract(transcript)}


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the API server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s = sub.add_parser("summarize", help="summarize one audio or .txt file")
    s.add_argument("file")
    s = sub.add_parser("eval", help="score against human summaries")
    s.add_argument("folder", nargs="?", default="samples")
    s.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.cmd == "summarize":
        result = summarize_path(args.file)
        out = Path(args.file).with_suffix(".summary.json")
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k != "transcript"}, indent=2))
        print(f"\nSaved to {out}")
    else:
        run_eval(args.folder, args.out)


if __name__ == "__main__":
    main()
