"""Minimal Groq API client (OpenAI-compatible endpoints): chat completions and Whisper transcription."""
import time
from pathlib import Path

import httpx

from .config import settings

BASE = "https://api.groq.com/openai/v1"


def _post(path: str, **kwargs) -> httpx.Response:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set (add it to your .env file)")
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    for attempt in range(3):
        resp = httpx.post(f"{BASE}{path}", headers=headers, timeout=600, **kwargs)
        if resp.status_code == 429 and attempt < 2:  # rate limited: wait as long as Groq asks (max 30 s), then retry
            time.sleep(min(float(resp.headers.get("retry-after", 5)), 30))
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError("unreachable")


def chat(system: str, user: str) -> str:
    """One chat completion that must answer with a JSON object; returns the raw text."""
    resp = _post("/chat/completions", json={
        "model": settings.groq_model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    return resp.json()["choices"][0]["message"]["content"]


def transcribe_audio(path: str) -> tuple[float, str]:
    """Transcribe one audio file with Groq's hosted Whisper; returns (duration_seconds, text)."""
    with open(path, "rb") as f:
        resp = _post("/audio/transcriptions",
                     files={"file": (Path(path).name, f, "audio/mpeg")},
                     data={"model": settings.groq_whisper_model, "response_format": "verbose_json", "temperature": "0"})
    body = resp.json()
    return float(body.get("duration") or 0), str(body.get("text", "")).strip()
