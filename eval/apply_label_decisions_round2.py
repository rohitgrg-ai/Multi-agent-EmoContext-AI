"""Round 2: apply the four final annotation decisions and the approved metadata redesign.

    python eval/apply_label_decisions_round2.py

Before writing: the dataset, the original archive and the existing audit log must match the recorded hashes,
and every value to be replaced must match its expected value. Otherwise nothing is written.
Writing: label cells (3), label_source (all rows) and review_needed (rows that held "yes").
Audit: AUDIT_LOG.md and audit_log.csv are appended to; their existing bytes are verified unchanged afterwards.
"""
import csv, datetime, hashlib, io, shutil, sys
from pathlib import Path

HERE = Path(__file__).parent
DATASET = HERE / "eval_dataset.csv"
ARCHIVE_V0 = HERE / "archive" / "eval_dataset_v0.csv"
ARCHIVE_V1 = HERE / "archive" / "eval_dataset_v1.csv"
AUDIT_MD, AUDIT_CSV = HERE / "AUDIT_LOG.md", HERE / "audit_log.csv"
EXPECTED_MD5 = {DATASET: "426a95993409bf0a606c41fa19c21b21", ARCHIVE_V0: "1203685820886497611824d5bb4f5fe8",
                AUDIT_MD: "023f2570a11bfae2a57f369ed343e9e4", AUDIT_CSV: "1866cd261d6b2158d96aa3c0ec5ee156"}
OLD_SOURCE = "drafted by assistant; pending human review"
REVIEWED = "assistant draft, human-reviewed 2026-11-15 (guideline rev 3)"
NOT_REVIEWED = "assistant draft, not human-reviewed"

LABEL_CHANGES = [
    ("SS04", "expected_emotion", "anger", "", "E2, E3", "Approved: resignation about lost sleep; no frustration at anyone; outside the seven labels."),
    ("SS13", "expected_emotion", "anger", "fear", "E2", "Approved: dread about an impossible task ahead."),
    ("AM07", "expected_sentiment", "negative", "", "S3", "Approved: negative only under one of two plausible readings."),
]
CONFIRMED = [("GP07", "expected_emotion", "joy", "G1, G2, G3", "Approved: keep joy; event and affection evenly present (G3).")]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def show(v):
    return "(blank)" if v == "" else v


def reviewed_ids():
    ids = {line.split("|")[1].strip() for line in (HERE / "LABEL_REVIEW.md").read_text(encoding="utf-8").splitlines()
           if line.startswith("| ") and line.split("|")[1].strip()[:2] in ("GP", "GN", "NE", "OS", "SS", "AM", "SN")}
    return ids | {"GN06"}


def main():
    for path, expected in EXPECTED_MD5.items():
        if md5(path) != expected:
            sys.exit(f"Stopped: {path.name} md5 {md5(path)} differs from the recorded {expected}")
    rows = list(csv.DictReader(open(DATASET, encoding="utf-8")))
    header, by_id = list(rows[0]), {r["id"]: r for r in rows}
    problems = [(p, c, by_id[p][c], v) for p, c, v, *_ in LABEL_CHANGES + [(p, c, v) for p, c, v, *_ in CONFIRMED] if by_id[p][c] != v]
    problems += [(r["id"], "label_source", r["label_source"], OLD_SOURCE) for r in rows if r["label_source"] != OLD_SOURCE]
    problems += [(r["id"], "review_needed", r["review_needed"], "yes or blank") for r in rows if r["review_needed"] not in ("yes", "")]
    reviewed = reviewed_ids()
    if len(reviewed) != 48 or not reviewed <= set(by_id):
        problems.append(("all", "reviewed set", len(reviewed), 48))
    if problems:
        sys.exit(f"Stopped: values differ from expectations: {problems}")
    print(f"Pre-check passed: 4 files match recorded hashes; {len(LABEL_CHANGES) + len(CONFIRMED)} label values, "
          f"{len(rows)} label_source values and {len(rows)} review_needed values as expected.")

    if not ARCHIVE_V1.exists():
        shutil.copy2(DATASET, ARCHIVE_V1)
    audit_md_before, audit_csv_before = AUDIT_MD.read_bytes(), AUDIT_CSV.read_bytes()
    before = {r["id"]: dict(r) for r in rows}
    changes = []
    for pid, col, old, new, rule, note in LABEL_CHANGES:
        by_id[pid][col] = new
        changes.append((pid, col, old, new, "label changed", rule, note))
    for r in rows:
        source = REVIEWED if r["id"] in reviewed else NOT_REVIEWED
        changes.append((r["id"], "label_source", r["label_source"], source, "metadata", "",
                        "Row reviewed against guideline rev 3." if r["id"] in reviewed else "Row not individually reviewed."))
        r["label_source"] = source
        if r["review_needed"] != "":
            changes.append((r["id"], "review_needed", r["review_needed"], "", "metadata", "",
                            "No unresolved fields remain after the round-2 decisions."))
            r["review_needed"] = ""
    with open(DATASET, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader(); writer.writerows(rows)

    after = {r["id"]: r for r in csv.DictReader(open(DATASET, encoding="utf-8"))}
    assert list(after) == list(before) and list(next(iter(after.values()))) == header, "row order, ids or columns changed"
    differences = {(p, c) for p in before for c in header if before[p][c] != after[p][c]}
    expected = {(p, c) for p, c, *_ in changes}
    assert differences == expected, f"unexpected cell changes: {sorted(differences ^ expected)}"
    allowed_columns = {"expected_emotion", "expected_sentiment", "label_source", "review_needed"}
    assert {c for _, c in differences} <= allowed_columns
    label_cells = {(p, c) for p, c in differences if c in ("expected_emotion", "expected_sentiment")}
    assert label_cells == {(p, c) for p, c, *_ in LABEL_CHANGES}, "a label other than the approved three changed"
    total_cells = len(before) * len(header)
    print(f"Post-check: {len(differences)} cells changed, exactly the expected set "
          f"({len(label_cells)} label, {sum(c == 'label_source' for _, c in differences)} label_source, "
          f"{sum(c == 'review_needed' for _, c in differences)} review_needed); {total_cells - len(differences)} cells identical.")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(AUDIT_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for pid, col, old, new, kind, rule, note in changes:
            writer.writerow([stamp, pid, col.replace("expected_", ""), col, old, new, kind, rule, note])
        for pid, col, value, rule, note in CONFIRMED:
            writer.writerow([stamp, pid, col.replace("expected_", ""), col, value, value, "confirmed, unchanged", rule, note])
    by_source = {s: sorted(p for p in before if after[p]["label_source"] == s) for s in (REVIEWED, NOT_REVIEWED)}
    cleared = sorted(p for p, c, *_ in changes if c == "review_needed")
    section = ["", "---", "", f"## Round 2: {stamp}", "",
               f"- Dataset before: md5 `{EXPECTED_MD5[DATASET]}` (saved as `eval/archive/eval_dataset_v1.csv`); "
               f"after: md5 `{md5(DATASET)}`.",
               f"- Cells changed: {len(differences)} ({len(label_cells)} labels, {len(by_source[REVIEWED]) + len(by_source[NOT_REVIEWED])} "
               f"label_source, {len(cleared)} review_needed); all other {total_cells - len(differences)} cells verified identical.",
               "", "### Label changes", "", "| Row | Field | Old | New | Rule | Note |", "|---|---|---|---|---|---|"]
    section += [f"| {p} | {c.replace('expected_', '')} | {show(o)} | {show(n)} | {r} | {note} |" for p, c, o, n, _, r, note in changes if c in allowed_columns - {"label_source", "review_needed"}]
    section += ["", "### Confirmed without change", "", "| Row | Field | Value | Rule | Note |", "|---|---|---|---|---|"]
    section += [f"| {p} | {c.replace('expected_', '')} | {show(v)} | {r} | {note} |" for p, c, v, r, note in CONFIRMED]
    section += ["", "### Metadata changes (every cell is listed in audit_log.csv)", "",
                f"- `label_source`: \"{OLD_SOURCE}\" → \"{REVIEWED}\" on {len(by_source[REVIEWED])} rows: "
                f"{', '.join(by_source[REVIEWED])}.",
                f"- `label_source`: \"{OLD_SOURCE}\" → \"{NOT_REVIEWED}\" on {len(by_source[NOT_REVIEWED])} rows (all others).",
                f"- `review_needed`: \"yes\" → (blank) on {len(cleared)} rows: {', '.join(cleared)}. Meaning from now on: "
                "blank = nothing open; otherwise the unresolved field names separated by ';'.", ""]
    with open(AUDIT_MD, "a", encoding="utf-8") as handle:
        handle.write("\n".join(section))

    assert AUDIT_MD.read_bytes()[:len(audit_md_before)] == audit_md_before, "existing AUDIT_LOG.md content changed"
    assert AUDIT_CSV.read_bytes()[:len(audit_csv_before)] == audit_csv_before, "existing audit_log.csv content changed"
    assert md5(ARCHIVE_V0) == EXPECTED_MD5[ARCHIVE_V0], "original archive changed"
    assert md5(ARCHIVE_V1) == EXPECTED_MD5[DATASET], "round-1 snapshot differs from the pre-round-2 dataset"
    print(f"Preservation: archive v0 unchanged; round-1 snapshot saved; previous audit entries byte-identical "
          f"(AUDIT_LOG.md first {len(audit_md_before)} bytes, audit_log.csv first {len(audit_csv_before)} bytes).")
    print(f"Final dataset md5: {md5(DATASET)}")


if __name__ == "__main__":
    main()
