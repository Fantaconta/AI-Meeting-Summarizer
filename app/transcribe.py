"""Speech-to-text with faster-whisper; long audio is split into chunks with ffmpeg."""
import subprocess
import tempfile
from pathlib import Path

from .config import settings

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(settings.whisper_model, compute_type="int8")
    return _model


def split_audio(path: str, workdir: str, seconds: int) -> list[str]:
    pattern = str(Path(workdir) / "chunk_%04d.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1",
         "-f", "segment", "-segment_time", str(seconds), pattern],
        check=True, capture_output=True,
    )
    return sorted(str(p) for p in Path(workdir).glob("chunk_*.wav"))


def transcribe_chunks(path: str) -> list[tuple[float, float, str]]:
    """Audio or video -> [(start_sec, end_sec, text)], one entry per chunk (ffmpeg extracts the audio track)."""
    model = _get_model()
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, chunk in enumerate(split_audio(path, tmp, settings.chunk_seconds)):
            segments, info = model.transcribe(chunk)
            text = " ".join(s.text.strip() for s in segments)
            start = i * settings.chunk_seconds
            if text.strip():
                out.append((float(start), float(start + info.duration), text))
    return out


def transcribe_file(path: str) -> str:
    return "\n".join(text for _, _, text in transcribe_chunks(path))
