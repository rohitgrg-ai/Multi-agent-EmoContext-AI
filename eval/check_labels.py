"""Consistency checks for eval/eval_dataset.csv, following eval/ANNOTATION_GUIDELINES.md (revision 3).

    python eval/check_labels.py                # check the dataset
    python eval/check_labels.py other.csv      # check another file with the same columns

Errors break a written rule. Warnings deserve a human look but may be correct (the N1 keyword list is a
heuristic, not a substitute for reading the post). Exit code 1 if there are errors.
"""
import csv, re, sys
from pathlib import Path

EMOTIONS = ["anger", "fear", "joy", "love", "neutral", "sadness", "surprise"]
EMOTION_SENTIMENT = {"anger": "negative", "fear": "negative", "sadness": "negative", "joy": "positive", "love": "positive",
                     "surprise": "neutral", "neutral": "neutral"}
DOMAIN = {"expected_sentiment": {"", "negative", "neutral", "positive"}, "expected_emotion": set(EMOTIONS) | {""},
          "sarcastic": {"yes", "no", "uncertain"}, "needs_support": {"yes", "no", "uncertain"},
          "intent": {"", "vent", "complain", "seek_help", "celebrate", "inform", "joke", "ask", "other"}}
N1 = re.compile(r"lately|every night|for weeks|for days|in days|can't sleep|can't focus|haven't eaten|couldn't leave|"
                r"hopeless|pointless|not good enough|no one|alone|disappeared|not okay|talk to me|scared to go home|"
                r"stopped answering|panic attacks|stay in bed|heavier|who to talk to|exhausted all the time", re.I)
REQUEST = re.compile(r"\?|can someone|please|don't know what to do|who to talk to", re.I)
APPRECIATION = re.compile(r"\bthank|grateful|appreciate", re.I)
LABEL_SOURCES = {"assistant draft, human-reviewed 2026-11-15 (guideline rev 3)", "assistant draft, not human-reviewed"}
REVIEWABLE_FIELDS = {"sentiment", "emotion", "sarcastic", "intent", "needs_support"}


def check(rows):
    errors, warnings = [], []
    ids, texts = [r["id"] for r in rows], [r["text"] for r in rows]
    if len(set(ids)) != len(ids) or len(set(texts)) != len(texts):
        errors.append(("all", "duplicate id or text"))
    for r in rows:
        pid = r["id"]
        for col, allowed in DOMAIN.items():
            if r[col] not in allowed:
                errors.append((pid, f"{col}={r[col]!r} is not an allowed value"))
        emo, sent, cat = r["expected_emotion"], r["expected_sentiment"], r["category"]
        if emo == "neutral" and sent not in ("neutral", ""):
            errors.append((pid, f"emotion neutral but sentiment {sent} (E3)"))
        if emo and sent and emo != "neutral" and EMOTION_SENTIMENT[emo] != sent:
            warnings.append((pid, f"emotion {emo} with sentiment {sent}; the model's mapping gives {EMOTION_SENTIMENT[emo]}"))
        if cat in ("obvious_sarcasm", "subtle_sarcasm") and r["sarcastic"] != "yes":
            errors.append((pid, f"category {cat} but sarcastic={r['sarcastic']}"))
        if cat in ("genuine_positive", "genuine_negative", "neutral", "support_needed") and r["sarcastic"] != "no":
            errors.append((pid, f"category {cat} but sarcastic={r['sarcastic']}"))
        if cat == "neutral" and (emo, sent) != ("neutral", "neutral"):
            errors.append((pid, f"neutral category but emotion/sentiment = {emo or 'blank'}/{sent or 'blank'}"))
        if r["needs_support"] == "yes" and not N1.search(r["text"]):
            errors.append((pid, "needs_support=yes but no N1 indicator in the text"))
        if r["needs_support"] == "no" and N1.search(r["text"]):
            warnings.append((pid, f"needs_support=no but the text contains a possible N1 indicator ('{N1.search(r['text']).group(0)}')"))
        if cat == "support_needed" and r["needs_support"] != "yes":
            warnings.append((pid, f"support_needed category but needs_support={r['needs_support']} (category is a sampling group)"))
        if r["intent"] == "seek_help" and not REQUEST.search(r["text"]):
            errors.append((pid, "intent seek_help but no request or question in the text (I3)"))
        if r["sarcastic"] == "no" and APPRECIATION.search(r["text"]) and emo not in ("joy", "love", ""):
            warnings.append((pid, f"appreciation wording with emotion {emo}"))
        if r["label_source"] not in LABEL_SOURCES:
            errors.append((pid, f"label_source {r['label_source']!r} is not one of the approved values"))
        open_fields = [f for f in r["review_needed"].split(";") if f]
        if any(f not in REVIEWABLE_FIELDS for f in open_fields):
            errors.append((pid, f"review_needed {r['review_needed']!r} must be blank or field names separated by ';'"))
        if open_fields and "not human-reviewed" in r["label_source"]:
            errors.append((pid, "review_needed lists open fields on a row that was never reviewed"))
    return errors, warnings


def status_counts(rows):
    """reviewed-final / reviewed-pending / never-reviewed, from label_source and review_needed."""
    counts = {"reviewed, final": 0, "reviewed, pending": 0, "never reviewed": 0}
    for r in rows:
        if "not human-reviewed" in r["label_source"]:
            counts["never reviewed"] += 1
        else:
            counts["reviewed, pending" if r["review_needed"] else "reviewed, final"] += 1
    return counts


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "eval_dataset.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    errors, warnings = check(rows)
    print(f"{path.name}: {len(rows)} rows, {len(errors)} error(s), {len(warnings)} warning(s); review status {status_counts(rows)}")
    for kind, items in (("ERROR", errors), ("warning", warnings)):
        for pid, message in items:
            print(f"  {kind:7} {pid}: {message}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
