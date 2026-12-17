# AI Meeting Summarizer

Turns a meeting recording (video or audio) into a transcript, a summary, decisions and action items with owners. Results are stored in PostgreSQL and served through a FastAPI API. There are two front ends on top of the same API: a web page and a Streamlit app.

```
video/audio -> Groq Whisper (10-minute chunks) -> Groq Llama (per section, then overall) -> PostgreSQL -> FastAPI
                      background job: status tracking, 3 retries, error recording
                                                  |
                              web page (/)   ·   Streamlit app   ·   any HTTP client
```

## What's in the project

| Part | Where |
| --- | --- |
| **API** (FastAPI) | `app/main.py`; start it with `python api.py`. Reference: [docs/API.md](docs/API.md) |
| **Streamlit app** | `streamlit_app/app.py` |
| **Web page** (plain HTML, served by the API at `/`) | `app/static/index.html` |
| Transcription (Groq-hosted Whisper, video or audio, timed chunks) | `app/transcribe.py`, `app/groq_client.py` |
| Summaries, decisions, action items (Groq Llama) | `app/summarize.py` |
| Database (PostgreSQL; SQLite also works) | `schema.sql`, `app/models.py`, `docker-compose.yml` |
| Background jobs, retries, status tracking | `app/pipeline.py` |
| Evaluation on 5 AMI meetings | `eval/evaluate.py`, `samples/` |
| Architecture diagram | `docs/architecture.md` |
| Whole project in one file | `standalone/meeting_summarizer.py` |

## Quick start

You need Python 3.10+, ffmpeg, Docker (for PostgreSQL) and a free Groq API key from https://console.groq.com/keys.

```bash
git clone https://github.com/Fantaconta/AI-Meeting-Summarizer.git
cd AI-Meeting-Summarizer
cp .env.example .env          # then put your GROQ_API_KEY in .env
docker compose up -d          # PostgreSQL, tables created from schema.sql
pip install -r requirements.txt
```

**1. Start the API**

```bash
python api.py                 # or: uvicorn api:app --reload
```

The API is at http://localhost:8000, with interactive docs at http://localhost:8000/docs. The web page is served at http://localhost:8000 too.

**2. Start the Streamlit app** (in a second terminal, with the API running)

```bash
streamlit run streamlit_app/app.py
```

It opens at http://localhost:8501. If the API is somewhere else, change "Backend API URL" in the sidebar or set `API_URL`.

**No Docker?** Set `DATABASE_URL=sqlite:///meetings.db` in `.env` and skip `docker compose`.

## Using it

1. Drop in a meeting **video or audio** file (MP4, MOV, WEBM, MKV, MP3, WAV, M4A), or paste a transcript.
2. Pick a notes style: **Concise**, **Detailed** or **Executive brief**.
3. Watch the progress: uploaded, listening, analyzing, ready.
4. Read the brief: an overview, a **section-by-section breakdown with timestamps** (the recording is cut into ~10-minute chunks and each chunk is analyzed), decisions, next steps with owners and due dates, and the full transcript.
5. Search past meetings by text or owner, download the notes, and retry failed jobs.

## API

Full reference with request and response examples: [docs/API.md](docs/API.md).

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness check |
| POST | `/meetings` | multipart: `title`, `audio` (video or audio file) or `transcript`, optional `style`; returns 202 and an id |
| GET | `/meetings/{id}/status` | `queued / transcribing / summarizing / done / failed`, attempts, error |
| GET | `/meetings/{id}` | summary, timed sections, decisions, action items, transcript |
| GET | `/meetings?q=&owner=` | search summaries and transcripts, or find a person's tasks |
| POST | `/meetings/{id}/retry` | re-run a failed meeting |

```bash
curl -F title="ES2011a" -F audio=@samples/ES2011a.mp3 localhost:8000/meetings
curl localhost:8000/meetings/1/status
curl localhost:8000/meetings/1
```

## AI services

Everything AI runs on [Groq](https://groq.com): speech-to-text with `whisper-large-v3-turbo` and summaries with `llama-3.3-70b-versatile`. If Groq retires a model, change `GROQ_MODEL` or `GROQ_WHISPER_MODEL` in `.env`. Nothing is downloaded or run locally.

Groq's free tier has rate limits, including a cap on audio minutes per hour. A rate-limited call is retried automatically, and a failed meeting can be retried from either front end. Pasted transcripts over `LLM_CHUNK_WORDS` words are analyzed in sections and merged.

## Repository layout

```
api.py               starts the API
app/                 FastAPI backend (main, models, db, pipeline, transcribe, summarize, groq_client, schemas, config)
app/static/          web page (single HTML file, no build step)
streamlit_app/       Streamlit app and its helpers
eval/                evaluation script (scores output against human summaries)
samples/             5 AMI meetings: .mp3 audio, .txt reference transcript, .human.json official summary
scripts/fetch_ami.py downloads AMI meetings and summaries from the AMI corpus site
standalone/          the whole project as one file
tests/               pytest suite (Groq calls mocked)
docs/                API reference, architecture diagram, the original case-study deck
schema.sql           PostgreSQL schema
docker-compose.yml   PostgreSQL for local development
```

## One-file version

```bash
pip install fastapi uvicorn python-multipart sqlalchemy "psycopg[binary]" httpx
export GROQ_API_KEY=your-key
python standalone/meeting_summarizer.py serve                    # API + web page, SQLite by default
python standalone/meeting_summarizer.py summarize samples/ES2011a.mp3
```

## Sample meetings and evaluation

`samples/` holds ES2002b, ES2005b, ES2008c, ES2011a and ES2014b from the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0, about 2.5 hours), each with AMI's official human summary, decisions and actions. `python scripts/fetch_ami.py --meetings <ids>` downloads others.

```bash
python -m eval.evaluate samples/    # writes eval/report.json
```

Metrics: summary token-F1, decision recall, action-item recall and precision (fuzzy match), and owner accuracy (only where a reference lists owners; AMI actions name roles). The misses in the report show where to refine the prompts in `app/summarize.py`.

## Tests

```bash
pytest
```

The suite covers the API, background jobs and retries, the Groq client, audio chunking, scoring and the Streamlit app, with the Groq calls mocked.

## Status

- Tested with `pytest`; the Groq calls are mocked, so no key is needed to run the tests.
- Not yet run end to end against a real Groq key. The evaluation scores and the prompt refinement that follows are still to do.
