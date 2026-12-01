"""Download AMI meetings straight from the AMI corpus site (groups.inf.ed.ac.uk/ami).

For each meeting this writes into samples/:
  <id>.mp3          headset-mix recording (mono, 24 kbps)
  <id>.txt          reference transcript, built from the manual word annotations
  <id>.human.json   official human summary: {"summary", "decisions", "action_items"}

Usage: python scripts/fetch_ami.py [--meetings ES2002b ES2005b ...] [--out samples]
Needs: ffmpeg on PATH. Corpus licence: CC BY 4.0 (cite the AMI corpus).
"""
import argparse
import json
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

BASE = "https://groups.inf.ed.ac.uk/ami"
ANN_URL = f"{BASE}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AUDIO_URL = BASE + "/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"
DEFAULT = ["ES2002b", "ES2005b", "ES2008c", "ES2011a", "ES2014b"]


def download(url: str, dest: Path, tries: int = 6):
    for i in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception as exc:  # the AMI server sometimes answers 503 briefly
            print(f"  retry {i + 1} for {url.rsplit('/', 1)[-1]}: {exc}")
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"could not download {url}")


def sentences(root: ET.Element, tag: str) -> list[str]:
    return [" ".join("".join(s.itertext()).split()) for el in root.iter(tag) for s in el.iter("sentence")]


def human_summary(zf: zipfile.ZipFile, mid: str) -> dict:
    root = ET.fromstring(zf.read(f"abstractive/{mid}.abssumm.xml"))
    return {
        "summary": " ".join(sentences(root, "abstract")),
        "decisions": sentences(root, "decisions"),
        # AMI actions name roles ("The industrial designer will ..."), not people, so no owner field
        "action_items": [{"task": t} for t in sentences(root, "actions")],
        "problems": sentences(root, "problems"),
    }


def transcript(zf: zipfile.ZipFile, mid: str) -> str:
    words = []
    for name in zf.namelist():
        m = re.fullmatch(rf"words/{mid}\.([A-Z])\.words\.xml", name)
        if not m:
            continue
        for w in ET.fromstring(zf.read(name)).iter("w"):
            if w.text:
                words.append((float(w.get("starttime", 0)), m.group(1), w.text, w.get("punc") == "true"))
    words.sort(key=lambda x: x[0])
    lines, cur_spk, cur = [], None, ""
    for _, spk, text, punc in words:
        if spk != cur_spk and cur:
            lines.append(f"Speaker {cur_spk}: {cur.strip()}")
            cur = ""
        cur_spk = spk
        cur += text if punc else " " + text
    if cur:
        lines.append(f"Speaker {cur_spk}: {cur.strip()}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meetings", nargs="+", default=DEFAULT)
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    zpath = Path("ami_public_manual_1.6.2.zip")
    if not zpath.exists():
        print("downloading annotations")
        download(ANN_URL, zpath)
    zf = zipfile.ZipFile(zpath)
    for mid in args.meetings:
        wav = Path(f"{mid}.wav")
        print(f"{mid}: downloading audio")
        download(AUDIO_URL.format(m=mid), wav)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-b:a", "24k", str(out / f"{mid}.mp3")], check=True)
        wav.unlink()
        (out / f"{mid}.txt").write_text(transcript(zf, mid))
        (out / f"{mid}.human.json").write_text(json.dumps(human_summary(zf, mid), indent=2))
        print(f"{mid}: done")
    zpath.unlink()


if __name__ == "__main__":
    main()
