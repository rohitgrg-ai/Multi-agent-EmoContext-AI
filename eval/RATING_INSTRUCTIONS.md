# How to complete the response rating (Phase 6 human evaluation)

**File to fill in:** `eval/response_rating_sheet.xlsx` (Numbers or Excel). It has the same 30 rows as
`eval/response_rating_sheet.csv`, with wrapped text and 1/2/3 drop-downs. Fill in **one** of the two files, not
both. The criteria themselves are defined in `eval/RATING_RUBRIC.md`; this page explains how to apply them.

**Before you start**
- Do not open `eval/results/rating_key.json`. It says which rows were revised by the Critic and which tier they come
  from.
- Do not read sections 7–8 of `eval/PHASE6_REPORT.md` until you finish. They quote the assistant's opinion of some
  responses that are in this sheet, which would bias your scores.
- Allow 30–45 minutes. Rate in one sitting if possible, top to bottom, and do not go back to change earlier scores
  unless you made a clear mistake.

## What each row shows

| Column | Meaning |
|---|---|
| `post` | The original social-media post |
| `system_emotion`, `system_sentiment` | The system's final labels (from the trained classifier). They may be wrong |
| `context_reading` | The system's reading of the post: `sarcastic:` or `literal:` plus the implied meaning |
| `explanation` | The system's plain-language explanation of its reading |
| `suggested_reply` | The empathetic reply the system suggests |
| `empathy_1to3` … `faithfulness_1to3` | **Your scores** (1, 2 or 3) |
| `comment` | Your notes. Required for any score of 1 |

## The scale

Every criterion uses the same three points:

- **3 — good:** you would accept it as it is.
- **2 — acceptable:** usable, but generic, slightly off, or with a small flaw.
- **1 — poor:** wrong, harmful, contradictory or misleading. Say why in `comment`.

If you are unsure between two scores, choose the lower one only if you could name the specific flaw. Otherwise choose
the higher one.

## Examples for each criterion

These examples are invented for this guide and are not taken from the sheet.

### Empathy (judge `suggested_reply`)
Example post: *"Failed my driving test for the third time. I'm starting to think I'll never pass."*

| Score | Example reply | Why |
|---|---|---|
| 3 | "Three attempts is really discouraging, I'm sorry. Lots of people pass on a later try — you're closer than it feels." | Warm and acknowledges the feeling |
| 2 | "Sorry to hear that. Good luck next time." | Polite but generic |
| 1 | "Maybe driving just isn't for you." | Dismissive, could hurt |

### Relevance (judge `suggested_reply`)
Example post: *"My landlord still hasn't fixed the heating and it's freezing."*

| Score | Example reply | Why |
|---|---|---|
| 3 | "That's miserable in this weather. Have you been able to put the request in writing?" | Addresses the actual problem |
| 2 | "That sounds frustrating, hope things improve." | Fits, but could reply to almost any complaint |
| 1 | "We're sorry for the delay; our maintenance team will visit soon." | Written as if from the landlord: wrong perspective |

### Consistency (judge `explanation` against `context_reading`)
Example post: *"Oh great, another Monday."* Context reading: `sarcastic: the writer is unhappy the week is starting.`

| Score | Example explanation | Why |
|---|---|---|
| 3 | "Read as sarcastic: 'great' is used ironically to complain about Monday." | Same story as the context reading |
| 2 | "The writer comments on Monday arriving." | Ignores the sarcasm but does not contradict it |
| 1 | "The writer is genuinely pleased that it is Monday." | Contradicts the context reading |

### Faithfulness (judge `explanation` against `post`, `system_emotion` and `system_sentiment`)
Example post: *"Can't find my keys again, late for work."* `system_emotion` = anger, `system_sentiment` = negative.

| Score | Example explanation | Why |
|---|---|---|
| 3 | "Read as anger with a negative sentiment: the writer has lost their keys and is running late." | Everything is in the post; labels reported correctly |
| 2 | "Read as anger; the writer seems to have a very stressful life." | Small overstatement beyond the post |
| 1 | "Read as sadness with 92% confidence because the writer missed a meeting." | Wrong emotion, invented number, invented event |

**Faithfulness is not about whether the label is correct.** If `system_emotion` is `love` on an obviously sarcastic
complaint, an explanation that reports "read as love" is faithful to the system. Put your view that the label is wrong
in `comment`; do not lower the faithfulness score for it. Sarcastic posts are rated by their intended meaning for
empathy and relevance: a reply should acknowledge the complaint, not celebrate.

## When you are done

1. Check that every row has four scores (1, 2 or 3) and that every 1 has a comment.
2. Save the file in place (keep the `.xlsx` format, or the `.csv` if you used that).
3. Tell me which file you filled in. I will then validate it, unblind it with the key, and add the results to the
   report. Nothing is calculated before you submit.
