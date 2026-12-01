"""LLM extraction: summary, decisions, action items as validated JSON."""
import json
import re

from pydantic import BaseModel, Field

from .config import settings

SYSTEM = """You turn meeting transcripts into structured notes.
Return ONLY a JSON object with this shape:
{"summary": "3-6 sentence summary",
 "decisions": ["each decision that was actually made"],
 "action_items": [{"task": "...", "owner": "person's name or null", "due": "date/deadline text or null"}]}
Rules: use only information in the transcript; never invent owners or dates (use null);
do not list discussion points as decisions."""


class ActionItemOut(BaseModel):
    task: str
    owner: str | None = None
    due: str | None = None


class Extraction(BaseModel):
    summary: str
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItemOut] = Field(default_factory=list)


def parse_extraction(raw: str) -> Extraction:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("LLM returned no JSON object")
    return Extraction.model_validate(json.loads(match.group(0)))


def extract(transcript: str) -> Extraction:
    import anthropic
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    msg = client.messages.create(
        model=settings.llm_model,
        max_tokens=2000,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Transcript:\n\n{transcript}"}],
    )
    return parse_extraction(msg.content[0].text)
