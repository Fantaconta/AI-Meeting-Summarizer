# Architecture

```mermaid
flowchart LR
    U[Client: web page, Streamlit app, or any HTTP client] -->|POST /meetings: recording or transcript| API[FastAPI]
    API -->|save file| FS[(uploads/)]
    API -->|insert status=queued| DB[(PostgreSQL)]
    API -->|BackgroundTasks| JOB[process_meeting]
    JOB -->|ffmpeg: extract audio, 10-minute chunks| W[Groq Whisper]
    W -->|text and duration per chunk| JOB
    JOB -->|each section's text| LLM[Groq Llama]
    LLM -->|JSON: title, summary, decisions, action items| JOB
    JOB -->|sections, overall summary, decisions, tasks; status=done, or failed after 3 attempts| DB
    U -->|GET /meetings/id/status, /meetings/id, /meetings?q=&owner=| API
    API --> DB
```

Status flow: `queued -> transcribing -> summarizing -> done` (or `failed`, retry with `POST /meetings/{id}/retry`).
Each attempt records `attempts` and `error`; failed attempts back off exponentially (2s, 4s) up to `MAX_RETRIES`.

Each recording becomes timed sections (about 10 minutes each). Every section is analyzed on its own, then an overall summary is written and duplicate decisions and tasks are merged.
