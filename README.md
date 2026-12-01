# AI Meeting Summarizer

**One-file version: `meeting_summarizer.py`** contains the entire project (FastAPI, Whisper, Gemini, PostgreSQL, background jobs with retries, evaluation).

```bash
pip install fastapi uvicorn python-multipart sqlalchemy "psycopg[binary]" faster-whisper google-genai   # + ffmpeg
export GEMINI_API_KEY=your-key
python meeting_summarizer.py serve                  # API + docs at http://localhost:8000/docs
python meeting_summarizer.py summarize samples/ES2008c.mp3
python meeting_summarizer.py eval samples/          # scores the 5 AMI meetings, writes eval_report.json
```

It uses SQLite by default; set `DATABASE_URL=postgresql+psycopg://meetings:meetings@localhost:5432/meetings` (with `docker compose up -d`) for PostgreSQL. The `app/` package, `summarize.py` and `eval/` below are the same project split into modules.

## Quick start (simplest way, with Gemini)

Get a key at https://aistudio.google.com/apikey, then:

```bash
pip install google-genai
export GEMINI_API_KEY=your-key        # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
python summarize.py samples/ES2008c.mp3
```

`summarize.py` sends the recording (or a `.txt` transcript) to Gemini and prints the summary, decisions and action items; the full result, including the transcript, is saved next to the input as `<name>.summary.json`. Set `GEMINI_MODEL` to use a different Gemini model (default `gemini-2.5-flash`). No Docker, database or ffmpeg needed.

Below is the fuller version of the project (API server, database, background jobs, evaluation).

Backend pipeline that turns meeting audio into a transcript, summary, decisions and action items (with owners), stores them in PostgreSQL and serves them through a FastAPI API. See `docs/architecture.md` for the diagram and `schema.sql` for the schema.

## Run it

```bash
cp .env.example .env            # put your GEMINI_API_KEY in .env
docker compose up -d            # PostgreSQL (schema auto-loaded)
pip install -r requirements.txt # also needs ffmpeg on PATH
uvicorn app.main:app --reload
```

The LLM is Gemini by default (`GEMINI_API_KEY`). Set `LLM_PROVIDER=ollama` to use a local [Ollama](https://ollama.com) model instead (`OLLAMA_URL`, `OLLAMA_MODEL`), or `anthropic` for Claude. If the API runs in Docker, use `http://host.docker.internal:11434`. Transcripts over `LLM_CHUNK_WORDS` words are extracted in chunks and merged, which helps smaller models on long meetings. Set `LLM_PROVIDER=anthropic` to use Claude instead.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/meetings` | multipart: `title` + `audio` file or `transcript` text; returns 202 and an id |
| GET | `/meetings/{id}/status` | `queued / transcribing / summarizing / done / failed`, attempts, error |
| GET | `/meetings/{id}` | transcript, summary, decisions, action items |
| GET | `/meetings?q=&owner=` | search summaries/transcripts, or find a person's tasks |
| POST | `/meetings/{id}/retry` | re-run a failed meeting |

```bash
curl -F title="Standup" -F audio=@samples/ami_EN2002a.mp3 localhost:8000/meetings
curl localhost:8000/meetings/1/status
```

## Sample meetings

`samples/` holds 5 meetings from the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0), downloaded directly from the AMI site by `scripts/fetch_ami.py`: ES2002b, ES2005b, ES2008c, ES2011a and ES2014b (about 2.5 hours). Each has:

- `<id>.mp3`: the headset-mix recording
- `<id>.txt`: reference transcript built from AMI's manual word annotations
- `<id>.human.json`: AMI's official human abstractive summary, decisions and actions

AMI actions name roles ("the industrial designer will..."), not people, so owner accuracy is only scored where a reference lists an owner. To use other meetings: `python scripts/fetch_ami.py --meetings ES2003a IS1001a`.

## Evaluation

`python -m eval.evaluate samples/` runs the LLM on each `samples/<name>.txt` transcript and scores it against `<name>.human.json`: summary token-F1, decision recall, action-item recall/precision (fuzzy match) and owner accuracy. Misses go to `eval/report.json` so the prompt in `app/summarize.py` can be refined. `samples/example_standup.*` shows a reference with owners.

## Status and known gaps

- Tested: API, status tracking, retries, JSON parsing and scoring (`pytest`, LLM mocked).
- **Not yet run end to end:** Whisper on the AMI audio and the real LLM calls (the build environment had no LLM key and could not download the Whisper model).
- The evaluation has not been run yet: it needs your Gemini key. Run it, read `eval/report.json`, and refine the prompt.
