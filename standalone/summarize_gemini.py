"""Simple meeting summarizer using Gemini.

Usage:  python standalone/summarize_gemini.py samples/ES2008c.mp3      (audio: mp3, wav, m4a, ...)
        python standalone/summarize_gemini.py samples/ES2008c.txt      (transcript text)
Needs:  pip install google-genai, and GEMINI_API_KEY in the environment.
Output: JSON with transcript, summary, decisions and action items; also saved next to the input as <name>.summary.json
"""
import json
import mimetypes
import os
import sys
from pathlib import Path

from google import genai
from google.genai import types

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

PROMPT = """You are a meeting assistant. From this meeting {kind}, return ONLY a JSON object:
{{"transcript": "full transcript, one line per speaker turn",
 "summary": "3-6 sentence summary",
 "decisions": ["each decision actually made"],
 "action_items": [{{"task": "...", "owner": "person or role, or null", "due": "deadline text or null"}}]}}
Use only what was said. Never invent owners or dates (use null)."""


def summarize(path: str) -> dict:
    p = Path(path)
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    if p.suffix.lower() == ".txt":
        parts = [PROMPT.format(kind="transcript"), p.read_text()]
    else:
        mime = mimetypes.guess_type(p.name)[0] or "audio/mpeg"
        parts = [PROMPT.format(kind="recording"), types.Part.from_bytes(data=p.read_bytes(), mime_type=mime)]
    resp = client.models.generate_content(
        model=MODEL,
        contents=parts,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    return json.loads(resp.text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    result = summarize(sys.argv[1])
    out = Path(sys.argv[1]).with_suffix(".summary.json")
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "transcript"}, indent=2))
    print(f"\nSaved to {out}")
