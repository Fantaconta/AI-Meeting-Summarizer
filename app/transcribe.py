"""Speech-to-text with Groq's hosted Whisper. Long audio or video is split into chunks with ffmpeg first."""
import subprocess
import tempfile
from pathlib import Path

from . import groq_client
from .config import settings


def split_audio(path: str, workdir: str, seconds: int) -> list[str]:
    """Extract the audio track and cut it into small mono MP3 chunks (keeps each upload well under Groq's size limit)."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-vn", "-ar", "16000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k",
         "-f", "segment", "-segment_time", str(seconds), str(Path(workdir) / "chunk_%04d.mp3")],
        check=True, capture_output=True,
    )
    return sorted(str(p) for p in Path(workdir).glob("chunk_*.mp3"))


def transcribe_chunks(path: str) -> list[tuple[float, float, str]]:
    """Audio or video -> [(start_sec, end_sec, text)], one entry per chunk."""
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, chunk in enumerate(split_audio(path, tmp, settings.chunk_seconds)):
            duration, text = groq_client.transcribe_audio(chunk)
            start = i * settings.chunk_seconds
            if text:
                out.append((float(start), float(start + duration), text))
    return out


def transcribe_file(path: str) -> str:
    return "\n".join(text for _, _, text in transcribe_chunks(path))
