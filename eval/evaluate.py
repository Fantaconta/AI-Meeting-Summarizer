"""Score generated summaries/action items against human-written references.

Layout:  samples/<name>.txt          transcript
         samples/<name>.human.json   {"summary": "...", "decisions": ["..."], "action_items": [{"task": "...", "owner": "optional"}]}
Usage:   python -m eval.evaluate samples/ [--out eval/report.json]
Metrics: summary token-F1, decision recall, action-item recall/precision (fuzzy match), owner accuracy (when the reference lists owners).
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


STOP = set("a an the to of and or will would should be is are was were for on in at by with that this it as we they their our".split())


def content_words(text: str) -> set[str]:
    return {w for w in tokens(text) if w not in STOP and len(w) > 2}


def similar(a: str, b: str) -> float:
    """Best of character similarity and content-word containment (robust to paraphrase)."""
    wa, wb = content_words(a), content_words(b)
    contain = len(wa & wb) / min(len(wa), len(wb)) if wa and wb else 0.0
    return max(difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio(), contain)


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
    with_owner = [(p, r) for p, r in matched if r.get("owner")]  # AMI references name roles, not owners
    owner_ok = sum(1 for p, r in with_owner if (p.get("owner") or "").lower() == r["owner"].lower())
    ref_dec = [{"task": d} for d in ref.get("decisions", [])]
    dec_matched, dec_misses, _ = match_items([{"task": d} for d in pred.get("decisions", [])], ref_dec, 0.4)
    return {
        "summary_f1": round(token_f1(pred["summary"], ref["summary"]), 3),
        "action_recall": round(len(matched) / n_ref, 3) if n_ref else None,
        "action_precision": round(len(matched) / n_pred, 3) if n_pred else None,
        "owner_accuracy": round(owner_ok / len(with_owner), 3) if with_owner else None,
        "decision_recall": round(len(dec_matched) / len(ref_dec), 3) if ref_dec else None,
        "missed_decisions": [m["task"] for m in dec_misses],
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
        print(transcript.stem, {k: v for k, v in report[transcript.stem].items() if not k.startswith(("missed", "extra"))})
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Report written to {args.out} ({len(report)} meetings)")


if __name__ == "__main__":
    main()
