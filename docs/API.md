# API reference

Base URL: `http://localhost:8000`. Interactive docs (try every endpoint in the browser): `http://localhost:8000/docs`.
No authentication; run it locally or put it behind your own gateway.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness check: `{"status": "ok"}` |
| POST | `/meetings` | Submit a meeting (recording or transcript). Returns `202` right away; processing runs in the background |
| GET | `/meetings/{id}/status` | Where is it? |
| GET | `/meetings/{id}` | The full result |
| GET | `/meetings?q=&owner=` | List meetings; filter by text or by action-item owner (partial, case-insensitive) |
| POST | `/meetings/{id}/retry` | Re-run a failed meeting |

## POST /meetings

Multipart form fields:

| Field | Required | Notes |
| --- | --- | --- |
| `title` | yes | Display name |
| `audio` | one of `audio` / `transcript` | Video or audio file (MP4, MOV, WEBM, MKV, MP3, WAV, M4A) |
| `transcript` | one of `audio` / `transcript` | Pasted transcript text |
| `style` | no | `concise` (default), `detailed` or `executive` |

```bash
curl -F title="Weekly sync" -F style=detailed -F audio=@samples/ES2011a.mp3 localhost:8000/meetings
```

```json
{"id": 1, "title": "Weekly sync", "status": "queued", "style": "detailed", "error": null, "attempts": 0}
```

Errors: `422` if neither `audio` nor `transcript` is sent, or `style` is not one of the three values.

## Status values

`queued` -> `transcribing` -> `summarizing` -> `done`, or `failed` (after 3 attempts; `error` holds the reason).
Poll `GET /meetings/{id}/status` every couple of seconds.

## GET /meetings/{id}

```json
{
  "id": 1, "title": "Weekly sync", "status": "done", "style": "detailed", "error": null, "attempts": 1,
  "summary": "The team agreed to ...",
  "sections": [
    {"idx": 0, "start_sec": 0.0, "end_sec": 600.0, "title": "Kickoff", "summary": "..."}
  ],
  "decisions": [{"text": "Ship on Monday"}],
  "action_items": [{"task": "Fix the login bug", "owner": "Ben", "due": "Thursday"}],
  "transcript": "...",
  "created_at": "2026-12-17T10:00:00Z"
}
```

`sections` are about 10 minutes each for recordings (with `start_sec` / `end_sec`); for pasted transcripts the times are `null`.
`owner` and `due` are `null` when the meeting did not say.

## Other calls

```bash
curl localhost:8000/meetings/1/status                  # progress
curl "localhost:8000/meetings?owner=ben"               # Ben's meetings
curl "localhost:8000/meetings?q=budget"                # text search
curl -X POST localhost:8000/meetings/1/retry           # retry a failed meeting
```
