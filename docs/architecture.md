# Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /meetings audio or transcript| API[FastAPI]
    API -->|save file| FS[(uploads/)]
    API -->|insert status=queued| DB[(PostgreSQL)]
    API -->|BackgroundTasks| JOB[process_meeting]
    JOB -->|ffmpeg chunks| W[faster-whisper]
    W -->|transcript| JOB
    JOB -->|transcript| LLM[Claude API]
    LLM -->|JSON: summary, decisions, action items| JOB
    JOB -->|store + status=done / failed after 3 retries| DB
    U -->|GET /meetings/id/status, /meetings/id, /meetings?q=&owner=| API
    API --> DB
```

Status flow: `queued -> transcribing -> summarizing -> done` (or `failed`, retry with `POST /meetings/{id}/retry`).
Each attempt records `attempts` and `error`; failed attempts back off exponentially (2s, 4s) up to `MAX_RETRIES`.
