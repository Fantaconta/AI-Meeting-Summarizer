"""Rebuild full meeting recordings + reference transcripts from the AMI corpus on Hugging Face.

The HF dataset `edinburghcstr/ami` (ihm config) stores utterance segments per speaker headset.
We place every segment on a shared timeline, mix to mono 16 kHz, and encode to MP3.

Usage: python scripts/fetch_ami.py [--shard test-00000-of-00004] [--n 5] [--out samples]
"""
import argparse
import io
import subprocess
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

URL = "https://huggingface.co/datasets/edinburghcstr/ami/resolve/main/ihm/{shard}.parquet"
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="test-00000-of-00004")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    local = Path(f"{args.shard}.parquet")
    if not local.exists():
        print("downloading", URL.format(shard=args.shard))
        urllib.request.urlretrieve(URL.format(shard=args.shard), local)

    segs = defaultdict(list)
    for batch in pq.ParquetFile(local).iter_batches(batch_size=200):
        for r in batch.to_pylist():
            segs[r["meeting_id"]].append(r)
    # prefer meetings whose segments are all in this shard (long, contiguous)
    chosen = sorted(segs, key=lambda m: -len(segs[m]))[: args.n]

    for mid in sorted(chosen):
        rows = sorted(segs[mid], key=lambda r: r["begin_time"])
        total = int((max(r["end_time"] for r in rows) + 1) * SR)
        mix = np.zeros(total, dtype=np.float32)
        for r in rows:
            data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            assert sr == SR, sr
            i = int(r["begin_time"] * SR)
            mix[i : i + len(data)] += data[: total - i]
        peak = float(np.abs(mix).max()) or 1.0
        mix = mix / max(peak, 1.0) * 0.95
        wav = io.BytesIO()
        sf.write(wav, mix, SR, format="WAV")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", "-", "-ac", "1", "-b:a", "24k", str(out / f"ami_{mid}.mp3")],
            input=wav.getvalue(), check=True,
        )
        text = "\n".join(f"{r['speaker_id']}: {r['text'].lower()}" for r in rows if r["text"].strip())
        (out / f"ami_{mid}.reference_transcript.txt").write_text(text)
        print(f"{mid}: {total/SR/60:.1f} min, {len(rows)} segments")


if __name__ == "__main__":
    main()
