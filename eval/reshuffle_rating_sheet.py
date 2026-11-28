"""Re-randomise the order of the 30-response rating sheet and remap the answer key (restores blinding).

    python eval/reshuffle_rating_sheet.py

Why: an earlier message disclosed which row numbers held the Critic-revised responses. This script keeps the same
30 responses with identical content and gives them a new order drawn from the operating system's random source
(not seed 42 and not derived from the previous order). The answer key is rewritten to the new row numbers.

It prints only checks and counts: never key contents, ids, tiers, categories or which rows were revised.
The previous sheet and key are moved to eval/archive/rating_order_v1/ (do not open them before rating).
Afterwards run eval/make_rating_workbook.py to rebuild the .xlsx from the new CSV.
"""
import csv, json, random, shutil
from pathlib import Path

HERE = Path(__file__).parent
SHEET, KEY = HERE / "response_rating_sheet.csv", HERE / "results" / "rating_key.json"
ARCHIVE = HERE / "archive" / "rating_order_v1"
RATING_COLUMNS = ["empathy_1to3", "relevance_1to3", "consistency_1to3", "faithfulness_1to3", "comment"]


def main():
    with open(SHEET, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle); header = reader.fieldnames; rows = list(reader)
    key = json.loads(KEY.read_text())
    assert len(rows) == len(key) == 30 and [r["item"] for r in rows] == [str(k["item"]) for k in key]
    assert all(not r[c].strip() for r in rows for c in RATING_COLUMNS), "sheet already has ratings; refusing"
    assert len({r["post"] for r in rows}) == 30, "posts must be unique to verify the remap"

    order = list(range(30))
    random.SystemRandom().shuffle(order)
    new_rows, new_key = [], []
    for new_item, old_index in enumerate(order, 1):
        new_rows.append({**rows[old_index], "item": str(new_item)})
        new_key.append({**key[old_index], "item": new_item})

    as_tuple = lambda r: tuple(r[h] for h in header if h != "item")
    assert sorted(map(as_tuple, rows)) == sorted(map(as_tuple, new_rows)), "content changed"
    old_id_by_post = {r["post"]: k["id"] for r, k in zip(rows, key)}
    assert all(old_id_by_post[r["post"]] == k["id"] for r, k in zip(new_rows, new_key)), "key remap mismatch"
    assert [k["item"] for k in new_key] == list(range(1, 31))
    assert order != list(range(30))

    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for path in (SHEET, KEY, HERE / "response_rating_sheet.xlsx"):
        if path.exists():
            shutil.move(str(path), ARCHIVE / path.name)
    with open(SHEET, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header); writer.writeheader(); writer.writerows(new_rows)
    KEY.write_text(json.dumps(new_key, indent=1))
    print("reshuffled 30 items: content identical, key remapped and verified; previous files moved to", ARCHIVE)


if __name__ == "__main__":
    main()
