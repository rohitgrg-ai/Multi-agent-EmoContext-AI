# Decision sheet (revision 3)

**Nothing has been applied to `eval/eval_dataset.csv`.** Final decisions below are recorded for the update;
pending items need your *accept* / *reject*. All reviewed rows are documented in `eval/ANNOTATION_GUIDELINES.md`.

## 1. Final decisions (no further input needed)

| # | Row ID | Field | Existing value | Final value | Changes CSV? | Rule applied | Confidence | Reason |
|---|---|---|---|---|---|---|---|---|
| 1 | AM06 | emotion | (blank) | neutral | yes | E3 | high | The text contains no emotional expression (no emotion words, emphasis or emoji), so the neutral definition applies. Reviewer decision, revision 3. |
| 2 | AM06 | sentiment | (blank) | neutral | yes | E3 | high | Follows from a neutral emotion: the text expresses no positive or negative feeling. Reviewer decision, revision 3. |
| 3 | GN06 | needs_support | no | no | no | N1, N3 | high | An ongoing feeling (missing someone) without any indication of ongoing distress or impairment does not meet N1. Reviewer decision, revision 3. |
| 4 | GN15 | intent | complain | complain (proposal 'vent' withdrawn) | no | I1 | medium | Dissatisfaction with an identifiable product failure; a named culprit is not required. |
| 5 | GP13 | emotion | joy | joy (proposal 'love' withdrawn) | no | G2, G3 | medium | The emphasis is the shared success ('we pulled through together'), i.e. happiness about an outcome. Note: the training taxonomy maps gratitude to love. |
| 6 | OS01 | intent | complain | complain (proposal 'vent' withdrawn) | no | I1 | medium | Dissatisfaction with an identifiable device behaviour. |
| 7 | OS15 | intent | complain | complain (proposal 'vent' withdrawn) | no | I1 | low | Dissatisfaction with an identifiable situation; the writer's own forgetfulness makes vent a reasonable alternative. |
| 8 | OS16 | intent | complain | complain (proposal 'vent' withdrawn) | no | I1 | medium | Dissatisfaction with an identifiable situation; joke is also defensible. |

Final decisions: 2 label changes (AM06 emotion and sentiment), 6 confirmations of existing values (GN06 and the 5 withdrawn proposals).

## 2. Pending human decisions (unresolved)

These 8 changes are **not accepted**. Write *accept* or *reject* in the last column.

| # | Row ID | Field | Existing value | Proposed value | Rule applied | Confidence | Reason | Your decision |
|---|---|---|---|---|---|---|---|---|
| 1 | GP07 | emotion | joy | love | G1 | medium | The post centres on warmth towards an animal (asleep on my lap), which is affection; joy remains defensible. | |
| 2 | GP07 | intent | other | celebrate | I4 | medium | 'Just adopted' announces a happy event. | |
| 3 | SS04 | emotion | anger | (blank) | E3 | medium | A feeling is expressed (resigned stress), so neutral does not fit; none of the seven labels clearly fits, so blank. | |
| 4 | SS06 | emotion | anger | (blank) | E3 | medium | Boredom is expressed, so not neutral; boredom is outside the seven labels and the training taxonomy drops it, so blank. | |
| 5 | SS13 | emotion | anger | fear | E2 | medium | Dread about an impossible task ahead is worry about the future (fear); anger fits only annoyance. | |
| 6 | AM07 | sentiment | negative | (blank) | S3 | medium | Negative only under the passive-aggressive reading; the sincere reading is neutral. | |
| 7 | SN08 | intent | seek_help | vent | I2, I3 | medium | The post states the writer's fear but asks nothing; needs_support stays yes, so the support indicator is kept. | |
| 8 | SN14 | needs_support | yes | uncertain | N2 | medium | Intense fear about a serious event, but no N1 indicator; treated like GN04 (surgery). | |

## 3. Consistency check of all 110 rows (run in memory; the CSV was not written)

Errors break a written rule. Warnings are worth a human look but may be correct.

### Scenario A: current CSV + final decisions

**2 error(s), 2 warning(s).**

| Type | Row | Finding |
|---|---|---|
| error | SN08 | intent seek_help but no request or question in the text (I3) |
| error | SN14 | needs_support=yes but no N1 indicator found in the text |
| warning | GN08 | needs_support=no but text contains a possible N1 indicator ('for weeks') |
| warning | SS12 | needs_support=no but text contains a possible N1 indicator ('no one') |

### Scenario B: A + all 8 pending accepted

**0 error(s), 3 warning(s).**

| Type | Row | Finding |
|---|---|---|
| warning | GN08 | needs_support=no but text contains a possible N1 indicator ('for weeks') |
| warning | SS12 | needs_support=no but text contains a possible N1 indicator ('no one') |
| warning | SN14 | support_needed category but needs_support=uncertain (category is a sampling group, not a label) |

### What was checked

- Allowed values for every label column; no duplicate ids or texts.
- E3: an emotion of neutral must have a neutral (or blank) sentiment; neutral-category rows must be neutral/neutral.
- Emotion vs sentiment against the model's mapping (warning only: people can label, say, surprise as positive).
- Sarcasm against the sampling category (sarcasm categories must be yes; genuine, neutral and support rows no).
- N1: needs_support = yes must show an indicator in the text; needs_support = no with a possible indicator is
  flagged. The indicator list is a keyword heuristic for review, not a replacement for reading the post.
- I3: seek_help must contain a request or a question.
- Appreciation wording paired with an emotion other than joy or love.
