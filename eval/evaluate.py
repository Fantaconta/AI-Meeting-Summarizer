"""Score generated summaries/action items against human-written references.

Layout:  samples/<name>.txt          transcript
         samples/<name>.human.json   {"summary": "...", "action_items": [{"task": "...", "owner": "..."}]}
Usage:   python -m eval.evaluate samples/ [--out eval/report.json]
Metrics: summary token-F1, action-item recall/precision (fuzzy task match), owner accuracy.
Misses are written to the report so prompts can be refined.
"""
import argparse
import difflib
import json
import re
from pathlib import Path

from app.summarize import extract


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def token_f1(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def match_items(pred: list[dict], ref: list[dict], threshold: float = 0.5):
    used, matched, misses = set(), [], []
    for r in ref:
        best, best_i = 0.0, None
        for i, p in enumerate(pred):
            s = similar(p["task"], r["task"])
            if i not in used and s > best:
                best, best_i = s, i
        if best_i is not None and best >= threshold:
            used.add(best_i)
            matched.append((pred[best_i], r))
        else:
            misses.append(r)
    extras = [p for i, p in enumerate(pred) if i not in used]
    return matched, misses, extras


def score_meeting(pred: dict, ref: dict) -> dict:
    matched, misses, extras = match_items(pred["action_items"], ref.get("action_items", []))
    n_ref, n_pred = len(ref.get("action_items", [])), len(pred["action_items"])
    owner_ok = sum(1 for p, r in matched if (p.get("owner") or "").lower() == (r.get("owner") or "").lower())
    return {
        "summary_f1": round(token_f1(pred["summary"], ref["summary"]), 3),
        "action_recall": round(len(matched) / n_ref, 3) if n_ref else None,
        "action_precision": round(len(matched) / n_pred, 3) if n_pred else None,
        "owner_accuracy": round(owner_ok / len(matched), 3) if matched else None,
        "missed_action_items": misses,
        "extra_action_items": extras,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="eval/report.json")
    args = ap.parse_args()
    report = {}
    for transcript in sorted(Path(args.folder).glob("*.txt")):
        ref_path = transcript.with_suffix(".human.json")
        if not ref_path.exists():
            continue
        pred = extract(transcript.read_text()).model_dump()
        report[transcript.stem] = score_meeting(pred, json.loads(ref_path.read_text()))
        print(transcript.stem, {k: v for k, v in report[transcript.stem].items() if not k.endswith("items")})
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Report written to {args.out} ({len(report)} meetings)")


if __name__ == "__main__":
    main()
