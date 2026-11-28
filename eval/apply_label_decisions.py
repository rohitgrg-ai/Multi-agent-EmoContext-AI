"""Apply reviewer-approved label decisions to eval/eval_dataset.csv, with an audit log.

    python eval/apply_label_decisions.py

Safety rules:
- Every approved change states the value it expects to replace; if the CSV no longer has that value the script
  stops without writing anything.
- The original file is archived once (eval/archive/eval_dataset_v0.csv) before the first write.
- After writing, every cell is compared with the original: only the approved cells may differ.
- Pending (unresolved) decisions are listed but never applied.
"""
import csv, datetime, hashlib, shutil, sys
from pathlib import Path

HERE = Path(__file__).parent
DATASET, ARCHIVE = HERE / "eval_dataset.csv", HERE / "archive" / "eval_dataset_v0.csv"
AUDIT_CSV, AUDIT_MD = HERE / "audit_log.csv", HERE / "AUDIT_LOG.md"
COL = {"sentiment": "expected_sentiment", "emotion": "expected_emotion", "sarcastic": "sarcastic", "intent": "intent",
       "needs_support": "needs_support"}

APPROVED = [
    ("AM06", "emotion", "", "neutral", "E3", "Approved by reviewer (revision 3): the text contains no emotional expression."),
    ("AM06", "sentiment", "", "neutral", "E3", "Approved by reviewer (revision 3): follows from a neutral emotion."),
    ("GP07", "intent", "other", "celebrate", "I4", "Accepted by reviewer: 'Just adopted' announces a happy event."),
    ("SS06", "emotion", "anger", "", "E3", "Accepted by reviewer on condition that the text expresses an emotion outside the "
     "taxonomy. Condition assessed as met: the sarcasm says reading the terms was a dull waste of a Saturday (boredom), "
     "with no blame or frustration aimed at anyone (anger under E2). Medium confidence; mild annoyance is a minority reading."),
    ("SN08", "intent", "seek_help", "vent", "I2, I3", "Accepted by reviewer: no request or question; needs_support stays yes."),
    ("SN14", "needs_support", "yes", "uncertain", "N2", "Accepted by reviewer: intense fear about a serious event, no N1 indicator."),
]
CONFIRMED_UNCHANGED = [("GN06", "needs_support", "no", "N1, N3", "Approved by reviewer: ongoing feeling without distress or impairment.")]
PENDING = [("GP07", "emotion", "joy", "love"), ("SS04", "emotion", "anger", ""), ("SS13", "emotion", "anger", "fear"),
           ("AM07", "sentiment", "negative", "")]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def show(v):
    return "(blank)" if v == "" else v


def main():
    rows = list(csv.DictReader(open(DATASET, encoding="utf-8")))
    header = list(rows[0])
    by_id = {r["id"]: r for r in rows}

    mismatches = [(pid, f, by_id[pid][COL[f]], old) for pid, f, old, *_ in APPROVED if by_id[pid][COL[f]] != old]
    mismatches += [(pid, f, by_id[pid][COL[f]], v) for pid, f, v, *_ in CONFIRMED_UNCHANGED + [(p, f, o) for p, f, o, _ in PENDING]
                   if by_id[pid][COL[f]] != v]
    if mismatches:
        sys.exit(f"Stopped: CSV values differ from the documented values: {mismatches}")
    print(f"Pre-check: all {len(APPROVED) + len(CONFIRMED_UNCHANGED) + len(PENDING)} documented current values match the CSV.")

    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        shutil.copy2(DATASET, ARCHIVE)
    before_md5 = md5(DATASET)
    for pid, field, old, new, *_ in APPROVED:
        by_id[pid][COL[field]] = new
    with open(DATASET, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader(); writer.writerows(rows)

    original = {r["id"]: r for r in csv.DictReader(open(ARCHIVE, encoding="utf-8"))}
    updated = list(csv.DictReader(open(DATASET, encoding="utf-8")))
    differences = {(r["id"], col) for r in updated for col in header if r[col] != original[r["id"]][col]}
    expected = {(pid, COL[f]) for pid, f, *_ in APPROVED}
    assert [r["id"] for r in updated] == list(original), "row order or ids changed"
    assert differences == expected, f"unexpected cell changes: {differences ^ expected}"
    unchanged_lines = sum(a == b for a, b in zip(ARCHIVE.read_text(encoding="utf-8").splitlines(),
                                                 DATASET.read_text(encoding="utf-8").splitlines()))
    print(f"Post-check: {len(differences)} cells changed, exactly the approved ones; "
          f"{len(updated) * len(header) - len(differences)} other cells identical; "
          f"{unchanged_lines} of {len(updated) + 1} lines byte-identical.")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(AUDIT_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "row", "field", "column", "old_value", "new_value", "action", "rule", "note"])
        for pid, field, old, new, rule, note in APPROVED:
            writer.writerow([stamp, pid, field, COL[field], old, new, "changed", rule, note])
        for pid, field, value, rule, note in CONFIRMED_UNCHANGED:
            writer.writerow([stamp, pid, field, COL[field], value, value, "confirmed, unchanged", rule, note])
        for pid, field, old, proposed in PENDING:
            writer.writerow([stamp, pid, field, COL[field], old, old, f"pending (proposed {show(proposed)}), not applied", "", ""])
    lines = ["# Label change audit log", "", f"- Applied: {stamp}", f"- Dataset before: md5 `{before_md5}` "
             f"(archived as `eval/archive/eval_dataset_v0.csv`)", f"- Dataset after: md5 `{md5(DATASET)}`",
             f"- Cells changed: {len(differences)}; all other {len(updated) * len(header) - len(differences)} cells verified identical.",
             "", "## Changes applied", "", "| Row | Field | Old | New | Rule | Note |", "|---|---|---|---|---|---|"]
    lines += [f"| {p} | {f} | {show(o)} | {show(n)} | {r} | {note} |" for p, f, o, n, r, note in APPROVED]
    lines += ["", "## Confirmed without change", "", "| Row | Field | Value | Rule | Note |", "|---|---|---|---|---|"]
    lines += [f"| {p} | {f} | {show(v)} | {r} | {note} |" for p, f, v, r, note in CONFIRMED_UNCHANGED]
    lines += ["", "## Still pending (not applied)", "", "| Row | Field | Current (kept) | Proposed |", "|---|---|---|---|"]
    lines += [f"| {p} | {f} | {show(o)} | {show(n)} |" for p, f, o, n in PENDING]
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audit log written: {AUDIT_MD.name}, {AUDIT_CSV.name}")


if __name__ == "__main__":
    main()
