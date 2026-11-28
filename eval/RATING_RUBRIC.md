# Response rating rubric (Phase 6)

Rate each row of `eval/response_rating_sheet.csv` on four criteria, **1 = poor, 2 = acceptable, 3 = good**.
Judge only what is in the row. Do not look up which agent or model produced it (the key is kept separately).
Use `comment` for anything notable, especially every score of 1.

| Criterion | 3 (good) | 2 (acceptable) | 1 (poor) |
|---|---|---|---|
| **Empathy** (suggested reply) | Warm and appropriate to the writer's situation and tone | Polite but generic, or slightly off in tone | Cold, dismissive, inappropriate, or could hurt the writer |
| **Relevance** (suggested reply) | Responds to what the post is actually about | Partly relevant or generic | Off-topic, or reads as written from the wrong perspective (e.g. replying as the person being complained about) |
| **Consistency** (explanation vs `context_reading`) | Explanation and the context reading tell the same story (e.g. both treat the post as sarcastic, or both as literal) | Minor tension, or one ignores the other | They contradict each other (e.g. context says literal, explanation calls it sarcastic) |
| **Faithfulness** (explanation vs the post and `system_emotion`/`system_sentiment`) | Everything stated is supported by the post and names the system's emotion correctly | Small overstatement or vagueness | States something not in the post, misstates the system's emotion or sentiment, or invents numbers |

Notes:
- `system_emotion` is the trained classifier's final label; it may be wrong. Faithfulness asks whether the
  explanation reports it accurately, not whether the label is correct.
- Rate sarcastic posts by their intended meaning: a reply to "I just love waiting two hours for a bus 🙄" should
  acknowledge the annoyance, not celebrate.
- About 30–45 minutes for 30 rows.
