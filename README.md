# AI Meeting Summarizer

Backend AI pipeline that turns meeting recordings into a transcript, a summary, decisions and action items (with owners), stores them in PostgreSQL and serves them through a FastAPI API.

```
audio -> Whisper (chunked) -> Gemini -> PostgreSQL -> FastAPI
              background job: status tracking, 3 retries, error recording
```

| Requirement | Where |
| --- | --- |
| Python + FastAPI | `app/main.py` |
| Whisper transcription (video or audio, split into timed chunks) | `app/transcribe.py` |
| LLM summary, decisions, action items | `app/summarize.py` (Gemini default; Ollama or Claude optional) |
| PostgreSQL storage | `schema.sql`, `app/models.py`, `docker-compose.yml` |
| Background processing | `app/pipeline.py` |
| Evaluation on 5+ meetings | `eval/evaluate.py` + `samples/` |
| Architecture diagram | `docs/architecture.md` |
| Web front end | `app/static/index.html`, served at `/` by the backend |

## Repository layout

```
app/                 FastAPI backend (main, models, db, pipeline, transcribe, summarize, schemas, config)
app/static/          web front end (single HTML page, no build step)
eval/                evaluation script (scores output against human summaries)
samples/             5 AMI meetings: .mp3 audio, .txt reference transcript, .human.json official summary
scripts/fetch_ami.py downloads AMI meetings + summaries from the AMI corpus site
standalone/          same project as single files: meeting_summarizer.py (everything), summarize_gemini.py (quick script)
tests/               pytest suite (LLM mocked)
docs/                architecture diagram and the original case-study deck
schema.sql           PostgreSQL schema
docker-compose.yml   PostgreSQL for local development
```

## Run the backend

Needs Python 3.10+, ffmpeg and Docker.

```bash
cp .env.example .env              # put your GEMINI_API_KEY in .env
docker compose up -d              # PostgreSQL, schema auto-loaded
pip install -r requirements.txt
uvicorn app.main:app --reload     # web app at http://localhost:8000 , API docs at /docs
```

Open http://localhost:8000 for the web app (blue, single page, no build step):

1. Drop in a meeting **video or audio** recording (MP4, MOV, WEBM, MP3, WAV, M4A), or switch to pasting a transcript.
2. Pick a notes style: **Concise**, **Detailed** or **Executive brief**.
3. Watch live progress (uploaded, listening, analyzing, ready).
4. Read the brief: overview, a **section-by-section breakdown with timestamps** (the recording is split into ~10-minute chunks and each is analyzed), decisions, next steps with owners and due dates, and the full transcript. "Copy notes" puts the brief on your clipboard.
5. Search past meetings by text or owner, and retry failed jobs.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/meetings` | multipart: `title`, `audio` (video or audio file) or `transcript`, optional `style`; returns 202 and an id |
| GET | `/meetings/{id}/status` | `queued / transcribing / summarizing / done / failed`, attempts, error |
| GET | `/meetings/{id}` | summary, timed sections, decisions, action items, transcript |
| GET | `/meetings?q=&owner=` | search summaries/transcripts, or find a person's tasks |
| POST | `/meetings/{id}/retry` | re-run a failed meeting |

```bash
curl -F title="ES2008c" -F audio=@samples/ES2008c.mp3 localhost:8000/meetings
curl localhost:8000/meetings/1
```

The LLM is Gemini by default. Set `LLM_PROVIDER=ollama` (local model, `OLLAMA_URL`, `OLLAMA_MODEL`) or `anthropic` in `.env` to switch. Transcripts over `LLM_CHUNK_WORDS` words are extracted in chunks and merged.

## Simpler options (no Docker or database)

```bash
pip install fastapi uvicorn python-multipart sqlalchemy "psycopg[binary]" faster-whisper google-genai
export GEMINI_API_KEY=your-key
python standalone/meeting_summarizer.py serve                    # whole project in one file (SQLite by default)
python standalone/meeting_summarizer.py summarize samples/ES2008c.mp3
python standalone/summarize_gemini.py samples/ES2008c.mp3        # Gemini listens to the audio directly, nothing else needed
```

## Sample meetings and evaluation

`samples/` holds ES2002b, ES2005b, ES2008c, ES2011a and ES2014b from the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0, about 2.5 hours), with AMI's official human summaries, decisions and actions. `python scripts/fetch_ami.py --meetings <ids>` downloads others.

```bash
python -m eval.evaluate samples/    # writes eval/report.json
```

Metrics: summary token-F1, decision recall, action-item recall/precision (fuzzy match) and owner accuracy (only where a reference lists owners; AMI actions name roles). The misses in the report are what you use to refine the prompt in `app/summarize.py`.

## Status

- Tested with `pytest` (LLM mocked): API, status tracking, retries, JSON parsing, chunked extraction, scoring.
- **Not yet run end to end** with a real Gemini key and the Whisper model. The evaluation results and prompt refinement are still to do.
