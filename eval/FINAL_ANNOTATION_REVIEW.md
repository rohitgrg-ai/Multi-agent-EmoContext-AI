# Final review: the four unresolved annotations, and metadata for reviewed labels

**Nothing in this document has been applied.** `eval/eval_dataset.csv`, `eval/AUDIT_LOG.md`, `eval/audit_log.csv`
and `eval/archive/eval_dataset_v0.csv` are unchanged. Reasoning uses the post text and guideline revision 3 only;
model predictions are not used.

Labels are shown as sentiment / emotion / sarcastic / intent / needs_support.

## 1. The four unresolved annotations

### GP07: emotion, joy → love

| | |
|---|---|
| Post | *Just adopted a rescue cat and she is already asleep on my lap* |
| Current labels | positive / **joy** / no / celebrate / no |
| Proposed | emotion **love** |
| Rules | G1 (warmth towards an animal is love), G2 (happiness about an event is joy), G3 (if both are equally present, keep the existing label) |

**Reasoning.** The post has two halves. "Just adopted a rescue cat" announces a happy event, which is joy (G2), and
you have already approved `intent = celebrate` on exactly that reading. "she is already asleep on my lap" is a
tender detail that expresses affection, which is love (G1). Neither half clearly dominates, so G3 applies.

**Recommendation: keep joy** (do not apply the change). Confidence: low to medium. This reverses my revision-1
recommendation: once intent was settled as `celebrate`, the event reading has explicit support in the labels,
and G3 says an even split keeps the existing value. Choosing love is still defensible.

### SS04: emotion, anger → blank

| | |
|---|---|
| Post | *Well, I guess sleep is optional when the assignment is due tomorrow* |
| Current labels | negative / **anger** / yes / vent / no |
| Proposed | emotion **(blank)** |
| Rules | E2 (anger needs annoyance or frustration), E3 (feelings outside the seven are left blank; neutral only if no feeling is expressed) |

**Reasoning.** The sarcasm ("sleep is optional") expresses resigned acceptance of losing sleep. There is no
irritation aimed at anyone or anything, so anger (E2) is not supported by the text. A feeling *is* expressed, so
neutral does not apply. Resignation and tiredness are outside the seven labels (E3). Fear is possible (deadline
stress), but the post shows acceptance rather than worry.

**Recommendation: blank** (apply). Confidence: medium. Alternative: fear.

### SS13: emotion, anger → fear

| | |
|---|---|
| Post | *Sure, I'll just finish a semester's worth of work in one weekend, no problem* |
| Current labels | negative / **anger** / yes / vent / no |
| Proposed | emotion **fear** |
| Rules | E2 (worry about a future outcome is fear; anger needs annoyance or frustration) |

**Reasoning.** The sarcasm ("no problem") says the task is impossible. The writer faces a workload that has not
happened yet and cannot be done in time, which is dread about a future outcome: fear under E2. Anger would need
frustration aimed at a cause (a teacher, a deadline-setter), and none is named or implied.

**Recommendation: fear** (apply). Confidence: medium. Alternative: keep anger if you read the post as irritation.

**SS04 and SS13 together.** Both are sarcastic workload posts, so decide them consistently. The recommended split
(SS04 blank, SS13 fear) rests on one difference in the text: SS04 *accepts* the outcome ("I guess"), so the
feeling is resignation; SS13 *faces* an impossible task ahead, so the feeling is dread. If you see them as the
same feeling, label both fear.

### AM07: sentiment, negative → blank

| | |
|---|---|
| Post | *Fine. Whatever you think is best.* |
| Current labels | **negative** / (blank) / uncertain / (blank) / no |
| Proposed | sentiment **(blank)** |
| Rules | S3 (sarcasm uncertain when both readings are plausible); blank when the text cannot settle a label |

**Reasoning.** The row is already labelled `sarcastic = uncertain`, with emotion and intent blank, because the post
can be read as sincere agreement or as passive-aggressive. "Negative" is true only under the passive-aggressive
reading, so keeping it commits the sentiment to one reading while every other field stays undecided. The one
textual cue for negativity is the curt "Fine." with a full stop; it is suggestive, not decisive.

**Recommendation: blank** (apply). Confidence: medium to high. Alternative: keep negative if you treat the curt
"Fine." as enough textual evidence, in which case sarcasm could arguably move to `yes` too.

### Summary of the four

| Row | Field | Current | Proposed | Recommendation | Confidence | Effect if applied |
|---|---|---|---|---|---|---|
| GP07 | emotion | joy | love | **keep joy** | low–medium | none |
| SS04 | emotion | anger | (blank) | **apply blank** | medium | SS04 leaves emotion metrics (96 → 95 emotion-labelled rows) |
| SS13 | emotion | anger | fear | **apply fear** | medium | stays in emotion metrics with a different label |
| AM07 | sentiment | negative | (blank) | **apply blank** | medium–high | AM07 leaves sentiment metrics (100 → 99 sentiment-labelled rows) |

## 2. Proposed metadata: `label_source` and `review_needed`

### Current state

- `label_source` is the same on all 110 rows: "drafted by assistant; pending human review".
- `review_needed = yes` marks the 31 rows flagged at drafting. 17 rows reviewed later (16 found in review + GN06)
  are blank, so the column does not say what was reviewed.
- 62 rows were never reviewed individually by a person.

### Proposal: two separate questions, two columns

**`label_source`: where the labels came from (provenance).** One of two values:

| Value | Meaning | Rows |
|---|---|---|
| `assistant draft, human-reviewed 2026-11-15 (guideline rev 3)` | A person reviewed this row against the guideline; field-level changes are in `audit_log.csv` | the 48 reviewed rows (47 + GN06) |
| `assistant draft, not human-reviewed` | Labels as drafted; no individual human review | the other 62 rows |

**`review_needed`: what is still open.** Blank when nothing is open, otherwise the open field names separated by
`;` (for example `emotion`). It no longer means "was flagged at drafting".

| Value | Rows (until the four decisions are made) |
|---|---|
| `emotion` | GP07, SS04, SS13 |
| `sentiment` | AM07 |
| (blank) | all other 106 rows |

Once you decide the four, their `review_needed` becomes blank. Together the two columns distinguish:

| State | `label_source` | `review_needed` |
|---|---|---|
| Reviewed and final | human-reviewed | blank |
| Reviewed, decision pending | human-reviewed | field name(s) |
| Never reviewed | not human-reviewed | blank |

### Why this matters for evaluation

Metrics can then be reported twice: on all labelled rows, and on the **human-reviewed subset only** (48 rows), so
nobody mistakes assistant-drafted labels for human ground truth. If you want every row human-reviewed before
P3 is evaluated, the 62 unreviewed rows are the remaining work; most are the clearer cases (for example the 16
neutral posts).

### How the update would be applied (after approval)

- Through `eval/apply_label_decisions.py` extended with a metadata step: it verifies current values first, changes
  only `label_source`, `review_needed` and the label cells you approve, and verifies every other cell.
- The existing `AUDIT_LOG.md` and `audit_log.csv` are **appended to**, never rewritten: a new dated section and
  new rows, with a check that the existing content is byte-identical. `eval/archive/eval_dataset_v0.csv` stays as is.
- `note` is left unchanged; decision reasons live in the audit log.
