"""Pure helpers for the Streamlit app (no Streamlit imports, so they are easy to test)."""


def fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    h, m, x = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{x:02d}" if h else f"{m:02d}:{x:02d}"


def section_label(section: dict) -> str:
    if section.get("start_sec") is None:
        return f"Section {section['idx'] + 1}"
    return f"{fmt_time(section['start_sec'])} – {fmt_time(section['end_sec'])}"


def notes_markdown(meeting: dict) -> str:
    """The brief as a Markdown document (used for the download button)."""
    out = [f"# {meeting['title']}", "", "## Summary", meeting.get("summary") or "", ""]
    if meeting["sections"]:
        out.append("## Breakdown")
        for s in meeting["sections"]:
            out.append(f"- **{section_label(s)} · {s.get('title') or ''}**: {s.get('summary') or ''}")
        out.append("")
    if meeting["decisions"]:
        out.append("## Decisions")
        out += [f"- {d['text']}" for d in meeting["decisions"]]
        out.append("")
    if meeting["action_items"]:
        out.append("## Next steps")
        for a in meeting["action_items"]:
            out.append(f"- {a['task']}" + (f" ({a['owner']})" if a.get("owner") else "") + (f", due {a['due']}" if a.get("due") else ""))
    return "\n".join(out).strip() + "\n"
