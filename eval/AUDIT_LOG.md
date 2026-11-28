# Label change audit log

- Applied: 2026-11-15 16:23:12
- Dataset before: md5 `1203685820886497611824d5bb4f5fe8` (archived as `eval/archive/eval_dataset_v0.csv`)
- Dataset after: md5 `426a95993409bf0a606c41fa19c21b21`
- Cells changed: 6; all other 1204 cells verified identical.

## Changes applied

| Row | Field | Old | New | Rule | Note |
|---|---|---|---|---|---|
| AM06 | emotion | (blank) | neutral | E3 | Approved by reviewer (revision 3): the text contains no emotional expression. |
| AM06 | sentiment | (blank) | neutral | E3 | Approved by reviewer (revision 3): follows from a neutral emotion. |
| GP07 | intent | other | celebrate | I4 | Accepted by reviewer: 'Just adopted' announces a happy event. |
| SS06 | emotion | anger | (blank) | E3 | Accepted by reviewer on condition that the text expresses an emotion outside the taxonomy. Condition assessed as met: the sarcasm says reading the terms was a dull waste of a Saturday (boredom), with no blame or frustration aimed at anyone (anger under E2). Medium confidence; mild annoyance is a minority reading. |
| SN08 | intent | seek_help | vent | I2, I3 | Accepted by reviewer: no request or question; needs_support stays yes. |
| SN14 | needs_support | yes | uncertain | N2 | Accepted by reviewer: intense fear about a serious event, no N1 indicator. |

## Confirmed without change

| Row | Field | Value | Rule | Note |
|---|---|---|---|---|
| GN06 | needs_support | no | N1, N3 | Approved by reviewer: ongoing feeling without distress or impairment. |

## Still pending (not applied)

| Row | Field | Current (kept) | Proposed |
|---|---|---|---|
| GP07 | emotion | joy | love |
| SS04 | emotion | anger | (blank) |
| SS13 | emotion | anger | fear |
| AM07 | sentiment | negative | (blank) |

---

## Round 2: 2026-11-15 16:30:25

- Dataset before: md5 `426a95993409bf0a606c41fa19c21b21` (saved as `eval/archive/eval_dataset_v1.csv`); after: md5 `7fafa3bb3d99b5cf4737c99637f68139`.
- Cells changed: 144 (3 labels, 110 label_source, 31 review_needed); all other 1066 cells verified identical.

### Label changes

| Row | Field | Old | New | Rule | Note |
|---|---|---|---|---|---|
| SS04 | emotion | anger | (blank) | E2, E3 | Approved: resignation about lost sleep; no frustration at anyone; outside the seven labels. |
| SS13 | emotion | anger | fear | E2 | Approved: dread about an impossible task ahead. |
| AM07 | sentiment | negative | (blank) | S3 | Approved: negative only under one of two plausible readings. |

### Confirmed without change

| Row | Field | Value | Rule | Note |
|---|---|---|---|---|
| GP07 | emotion | joy | G1, G2, G3 | Approved: keep joy; event and affection evenly present (G3). |

### Metadata changes (every cell is listed in audit_log.csv)

- `label_source`: "drafted by assistant; pending human review" → "assistant draft, human-reviewed 2026-11-15 (guideline rev 3)" on 48 rows: AM01, AM02, AM03, AM04, AM05, AM06, AM07, AM08, AM09, AM10, AM11, AM12, AM13, AM14, GN01, GN03, GN04, GN06, GN07, GN11, GN14, GN15, GN16, GP03, GP05, GP07, GP09, GP11, GP12, GP13, GP15, OS01, OS04, OS05, OS08, OS13, OS15, OS16, SN08, SN09, SN14, SS04, SS05, SS06, SS07, SS12, SS13, SS16.
- `label_source`: "drafted by assistant; pending human review" → "assistant draft, not human-reviewed" on 62 rows (all others).
- `review_needed`: "yes" → (blank) on 31 rows: AM01, AM02, AM03, AM04, AM05, AM06, AM07, AM08, AM09, AM10, AM11, AM12, AM13, AM14, GN01, GN03, GN04, GN11, GN15, GP05, GP07, GP09, GP11, GP15, OS08, SN09, SS04, SS06, SS12, SS13, SS16. Meaning from now on: blank = nothing open; otherwise the unresolved field names separated by ';'.
