"""Streamlit front end for the AI Meeting Summarizer.

It talks to the FastAPI backend over HTTP, so start the backend first:
    uvicorn app.main:app --reload
    streamlit run streamlit_app/app.py
Set API_URL if the backend is not at http://localhost:8000.
"""
import os
import sys
import time
from pathlib import Path

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notes import fmt_time, notes_markdown, section_label  # noqa: E402

DEFAULT_API = os.environ.get("API_URL", "http://localhost:8000")
STYLES = {"Concise notes": "concise", "Detailed notes": "detailed", "Executive brief": "executive"}
STAGES = {
    "queued": "Uploaded. Getting started…",
    "transcribing": "Listening: extracting the audio and splitting it into sections…",
    "summarizing": "Analyzing: reading each section for topics, decisions and owners…",
}

st.set_page_config(page_title="Recap · AI meeting notes", page_icon="📝", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 4rem; max-width: 1200px; }
    h1 { font-family: Georgia, 'Times New Roman', serif; font-size: 2.6rem !important; letter-spacing: -.5px; margin-bottom: 0; }
    .accent { color: #2563eb; }
    .eyebrow { font-size: .75rem; letter-spacing: .16em; font-weight: 700; color: #5a6f8f; text-transform: uppercase; }
    [data-testid="stMetricValue"] { color: #1f4fd8; font-family: Georgia, serif; }
    </style>""",
    unsafe_allow_html=True,
)


def api(method: str, path: str, **kwargs):
    resp = httpx.request(method, f"{st.session_state.api_url.rstrip('/')}{path}", timeout=300, **kwargs)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"{resp.status_code}: {detail}")
    return resp.json()


def wait_for(meeting_id: int, poll_seconds: float = 2.0, max_polls: int = 900):
    """Poll the backend until the meeting is done or failed, showing the current stage."""
    with st.status("Processing your meeting…", expanded=True) as box:
        status = {"status": "queued"}
        for _ in range(max_polls):
            status = api("GET", f"/meetings/{meeting_id}/status")
            if status["status"] in ("done", "failed"):
                break
            box.update(label=STAGES.get(status["status"], status["status"]))
            time.sleep(poll_seconds)
        if status["status"] == "done":
            box.update(label="Your brief is ready", state="complete", expanded=False)
        else:
            box.update(label="Processing failed", state="error")


def show_brief(meeting_id: int):
    m = api("GET", f"/meetings/{meeting_id}")
    st.subheader(m["title"])
    if m["status"] == "failed":
        st.error(f"After {m['attempts']} attempt(s): {m['error'] or 'something went wrong.'}")
        if st.button("Try again", key=f"retry{meeting_id}"):
            api("POST", f"/meetings/{meeting_id}/retry")
            wait_for(meeting_id)
            st.rerun()
        return
    if m["status"] != "done":
        st.info(f"Status: {m['status']}. Refresh in a moment.")
        if st.button("Refresh", key=f"refresh{meeting_id}"):
            st.rerun()
        return

    st.caption(f"Notes style: {m['style']}")
    a, b, c = st.columns(3)
    a.metric("Sections", len(m["sections"]))
    b.metric("Decisions", len(m["decisions"]))
    c.metric("Action items", len(m["action_items"]))
    st.markdown("##### Overview")
    st.info(m["summary"] or "No summary.")
    if m["sections"]:
        total = m["sections"][-1]["end_sec"]
        st.markdown(f"##### Breakdown{f' · {fmt_time(total)} in {len(m['sections'])} sections' if total else ''}")
        for s in m["sections"]:
            with st.expander(f"{section_label(s)} · {s['title'] or 'Untitled'}", expanded=False):
                st.write(s["summary"])
    st.markdown("##### Decisions")
    if m["decisions"]:
        for d in m["decisions"]:
            st.markdown(f"✅ {d['text']}")
    else:
        st.caption("No explicit decisions found.")
    st.markdown("##### Next steps")
    if m["action_items"]:
        st.dataframe(
            [{"Task": x["task"], "Owner": x["owner"] or "–", "Due": x["due"] or "–"} for x in m["action_items"]],
            hide_index=True, width="stretch",
        )
    else:
        st.caption("No action items found.")
    st.download_button("Download notes (.md)", notes_markdown(m), file_name=f"{m['title']}.md", mime="text/markdown")
    if m["transcript"]:
        with st.expander("Full transcript"):
            st.text(m["transcript"])


# ------------------------------------------------------------------ sidebar
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API
with st.sidebar:
    st.header("Recap")
    st.text_input("Backend API URL", key="api_url")
    try:
        api("GET", "/health")
        st.success("Backend connected")
        backend_ok = True
    except Exception:  # noqa: BLE001
        st.error("Backend not reachable. Start it with: uvicorn app.main:app")
        backend_ok = False
    st.divider()
    st.subheader("Recent meetings")
    q = st.text_input("Search text")
    owner = st.text_input("Filter by owner")
    if backend_ok:
        params = {k: v for k, v in {"q": q, "owner": owner}.items() if v.strip()}
        try:
            meetings = api("GET", "/meetings", params=params)
        except RuntimeError as err:
            meetings = []
            st.error(str(err))
        if not meetings:
            st.caption("Nothing here yet.")
        for mt in meetings:
            icon = {"done": "🟢", "failed": "🔴"}.get(mt["status"], "🟡")
            if st.button(f"{icon} {mt['title']}", key=f"open{mt['id']}", width="stretch"):
                st.session_state.current = mt["id"]

# ------------------------------------------------------------------ main page
st.markdown('<div class="eyebrow">From conversation to clarity</div>', unsafe_allow_html=True)
st.markdown('<h1>Every decision, captured.<br><span class="accent">Every next step, clear.</span></h1>', unsafe_allow_html=True)
st.write("Drop in a meeting video or audio recording. Recap splits it into sections, listens to each one, "
         "and hands back a clean brief with decisions, owners and follow-ups.")

left, right = st.columns([2, 3], gap="large")
with left:
    with st.container(border=True):
        st.subheader("New meeting")
        source = st.radio("Source", ["Recording", "Paste a transcript"], horizontal=True, label_visibility="collapsed")
        upload, transcript = None, ""
        if source == "Recording":
            upload = st.file_uploader("Meeting recording", type=["mp4", "mov", "webm", "mkv", "mp3", "wav", "m4a"],
                                      help="Video or audio. Up to 500 MB.")
        else:
            transcript = st.text_area("Transcript", height=200, placeholder="Paste your meeting transcript here…")
        title = st.text_input("Meeting title", placeholder="e.g. Product weekly sync")
        style_label = st.selectbox("Notes style", list(STYLES))
        if st.button("Generate notes", type="primary", width="stretch", disabled=not backend_ok):
            if source == "Recording" and upload is None:
                st.warning("Add a recording first.")
            elif source != "Recording" and not transcript.strip():
                st.warning("Paste a transcript first.")
            else:
                name = title.strip() or (Path(upload.name).stem if upload else "Untitled meeting")
                data = {"title": name, "style": STYLES[style_label]}
                files = None
                if upload is not None:
                    files = {"audio": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")}
                else:
                    data["transcript"] = transcript
                try:
                    created = api("POST", "/meetings", data=data, files=files)
                    st.session_state.current = created["id"]
                    st.session_state.pending = created["id"]
                except RuntimeError as err:
                    st.error(str(err))

with right:
    if st.session_state.get("pending"):
        pending = st.session_state.pop("pending")
        wait_for(pending)
    current = st.session_state.get("current")
    if current and backend_ok:
        try:
            show_brief(current)
        except RuntimeError as err:
            st.error(str(err))
    else:
        with st.container(border=True):
            st.markdown("### Your brief will appear here")
            st.caption("Add a recording to reveal the section-by-section breakdown, key decisions and next actions.")
