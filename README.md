# AI Meeting Summarizer

Backend pipeline that turns meeting audio into a transcript, summary, decisions and action items (with owners), stores them in PostgreSQL and serves them through a FastAPI API. See `docs/architecture.md` for the diagram and `schema.sql` for the schema.

## Run it

```bash
ollama pull llama3.1:8b         # local LLM, no API key needed
cp .env.example .env
docker compose up -d            # PostgreSQL (schema auto-loaded)
pip install -r requirements.txt # also needs ffmpeg on PATH
uvicorn app.main:app --reload
```

The LLM runs through [Ollama](https://ollama.com) (`OLLAMA_URL`, `OLLAMA_MODEL`). If the API runs in Docker, use `http://host.docker.internal:11434`. Transcripts over `LLM_CHUNK_WORDS` words are extracted in chunks and merged, which helps smaller models on long meetings. Set `LLM_PROVIDER=anthropic` to use Claude instead.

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

`samples/` holds 5 meetings from the AMI corpus (Hugging Face `edinburghcstr/ami`, ihm test split, CC BY 4.0): EN2002a-d and ES2004b, about 3 hours in total. Each has an MP3 and the corpus's human reference transcript. `scripts/fetch_ami.py` rebuilds them (mixes the per-speaker segments into one recording).

## Evaluation

`python -m eval.evaluate samples/` runs the LLM on each `samples/<name>.txt` transcript and scores it against `samples/<name>.human.json` (summary token-F1, action-item recall/precision, owner accuracy), writing misses to `eval/report.json`. `samples/example_standup.*` shows the format.

## Status and known gaps

- Tested: API, status tracking, retries, JSON parsing and scoring (`pytest`, LLM mocked).
- **Not yet run end to end:** Whisper on the AMI audio and the real LLM calls (the build environment had no Ollama server or Whisper model download).
- **Human summaries still needed:** the HF AMI dataset has transcripts only. Write `ami_*.human.json` files (or take AMI's official abstractive summaries) before running the evaluation, then refine the prompt in `app/summarize.py` from the recorded misses.
