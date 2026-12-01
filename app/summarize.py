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


def parse_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("LLM returned no JSON object")
    return json.loads(match.group(0))


def parse_extraction(raw: str) -> Extraction:
    return Extraction.model_validate(parse_json(raw))


def _chat(system: str, user: str) -> str:
    """Send one request to the configured LLM provider and return the raw text."""
    if settings.llm_provider == "ollama":
        import httpx
        resp = httpx.post(
            f"{settings.ollama_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_ctx": settings.ollama_num_ctx},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=900,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    if settings.llm_provider == "gemini":
        from google import genai
        from google.genai import types
        resp = genai.Client(api_key=settings.gemini_api_key or None).models.generate_content(
            model=settings.gemini_model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json", temperature=0),
        )
        return resp.text
    import anthropic
    msg = anthropic.Anthropic(api_key=settings.anthropic_api_key).messages.create(
        model=settings.llm_model, max_tokens=2000, system=SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text


def _chunks(transcript: str, max_words: int) -> list[str]:
    """Split on line boundaries into pieces of roughly max_words words."""
    pieces, cur, count = [], [], 0
    for line in transcript.splitlines() or [transcript]:
        n = len(line.split())
        if cur and count + n > max_words:
            pieces.append("\n".join(cur))
            cur, count = [], 0
        cur.append(line)
        count += n
    if cur:
        pieces.append("\n".join(cur))
    return pieces


MERGE_SYSTEM = """You merge partial meeting summaries into one. Return ONLY JSON: {"summary": "3-6 sentence summary of the whole meeting"}."""


def _dedupe(items, key):
    seen, out = set(), []
    for it in items:
        k = key(it).strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out


STYLES = {
    "concise": "Keep summaries short: 2-4 sentences.",
    "detailed": "Write thorough summaries that cover every topic discussed, in 5-8 sentences.",
    "executive": "Write for a busy executive: lead with outcomes, risks and next steps, in 2-3 sentences.",
}

SECTION_SYSTEM = """You turn one section of a meeting transcript into structured notes.
Return ONLY a JSON object:
{{"title": "short topic title, max 8 words",
 "summary": "summary of this section",
 "decisions": ["each decision actually made in this section"],
 "action_items": [{{"task": "...", "owner": "person's name or role, or null", "due": "deadline text or null"}}]}}
{style}
Rules: use only information in the transcript; never invent owners or dates (use null);
do not list discussion points as decisions."""


class Section(BaseModel):
    title: str = ""
    summary: str = ""


class Analysis(BaseModel):
    summary: str
    sections: list[Section]
    decisions: list[str]
    action_items: list[ActionItemOut]


def split_transcript(transcript: str, max_words: int | None = None) -> list[str]:
    return _chunks(transcript, max_words or settings.llm_chunk_words)


def analyze(texts: list[str], style: str = "concise") -> Analysis:
    """Analyze each section of a meeting, then combine into an overall summary, decisions and actions."""
    style_rule = STYLES.get(style, STYLES["concise"])
    system = SECTION_SYSTEM.format(style=style_rule)
    sections, decisions, actions = [], [], []
    for text in texts:
        data = parse_json(_chat(system, f"Transcript section:\n\n{text}"))
        ex = Extraction.model_validate(data)
        sections.append(Section(title=str(data.get("title", "")).strip(), summary=ex.summary))
        decisions += ex.decisions
        actions += ex.action_items
    if len(sections) == 1:
        overall = sections[0].summary
    else:
        joined = "\n".join(f"Part {i + 1} ({s.title}): {s.summary}" for i, s in enumerate(sections))
        merge = f'You merge partial meeting summaries into one overall summary. {style_rule} Return ONLY JSON: {{"summary": "..."}}.'
        overall = str(parse_json(_chat(merge, joined)).get("summary", ""))
    return Analysis(
        summary=overall, sections=sections,
        decisions=_dedupe(decisions, lambda d: d),
        action_items=_dedupe(actions, lambda a: a.task),
    )


def extract(transcript: str) -> Extraction:
    pieces = _chunks(transcript, settings.llm_chunk_words)
    parts = [parse_extraction(_chat(SYSTEM, f"Transcript:\n\n{p}")) for p in pieces]
    if len(parts) == 1:
        return parts[0]
    joined = "\n".join(f"Part {i + 1}: {p.summary}" for i, p in enumerate(parts))
    summary = parse_json(_chat(MERGE_SYSTEM, joined))["summary"]
    return Extraction(
        summary=summary,
        decisions=_dedupe([d for p in parts for d in p.decisions], lambda d: d),
        action_items=_dedupe([a for p in parts for a in p.action_items], lambda a: a.task),
    )
