# Phase 7 — Agent Quality Improvement Report

Status: **in progress.** P5a complete and accepted (2026-11-15). P1 not started (awaiting approval).

Rules for this phase:
- Phase 6 results are the immutable baseline. No Phase 6 file is modified.
- All results on the existing 110 posts are **development-set results**: these posts are used both to develop the
  fixes and to measure them.
- T2 (48 posts, human-reviewed labels, biased towards hard cases) and T3 (62 posts, assistant-drafted labels, not
  ground truth) are reported separately.
- Prompts use invented examples only.
- One priority at a time. Approval is required after each one, and nothing is committed without approval.

Execution order: P5a → P1 → P2 → P3 → P4 → P5b → P5c → final 110-post pipeline run.

## Baseline: Response–Context consistency

Two separate records:

| Record | File | What it is |
|---|---|---|
| Automatic | `p5a/baseline_rescored.json` | Phase 6 outputs rescored with the P5a negation-aware scorer (`eval/score_phase7.py`) |
| Manual | `p5a/manual_assessment.json` | Assistant judgements of the flagged explanations, reviewed by the project owner (owner decided GP02 and AM08) |

**Final explanations, per tier (development set):**

| Tier | Checked | Automatic flags (P5a scorer) | Manually judged genuine | Automatic false positives |
|---|---|---|---|---|
| T2 | 48 | 4: AM02, AM08, GN03, GP03 | 4: AM02, AM08, GN03, GP03 | 0 |
| T3 | 62 | 2: GP02, NE12 | 1: NE12 | 1: GP02 |

- **6 automatic flags vs 5 genuine contradictions.** The difference is GP02. Its explanation only reports the
  classifier's sarcasm probability ("listed at 52%") and calls the intent genuine. Reporting a probability is not a
  claim that the post is sarcastic, so the project owner decided it is a false positive.
- **AM08 is kept as genuine.** It describes a high probability of sarcasm and then gives a non-sarcastic
  interpretation.
- The scorer was deliberately **not** extended to tell probability reports apart from sarcasm claims (owner decision:
  no broader semantic change in P5a). It therefore still flags GP02. Phase 7 will report both counts for every later
  measurement.
- **First drafts:** the automatic flags are the same six IDs. Revised posts have different first-draft text, and
  first drafts were not manually assessed.
- **Not measured:** contradictions the scorer misses. The other 101 explanations were not reviewed one by one.

## P5a — Negation handling in the evaluation scorer (complete, accepted)

- **Change:** a sarcasm or literal word is not counted as a claim when a negator appears up to 6 words before it in
  the same sentence.
  - Exceptions: "no doubt", "not only", "without doubt", "no question".
  - Word lists and decision rule are imported unchanged from `eval/score_phase6.py`.
  - The legacy rule was verified to reproduce the 9 Phase 6 flags exactly before rescoring.
- **Files:** `eval/score_phase7.py`, `eval/test_score_phase7.py` (11 tests, invented sentences),
  `eval/results/phase7/p5a/baseline_rescored.json`. `eval/score_phase6.py` and `phase6_scores.json` are unchanged.
- **Tests:** 11/11 P5a tests passed. The production fast suite is unchanged: 168 passed.
- **Before → after (automatic flags, final explanations):**
  - T2: 5 → 4 (AM09 removed).
  - T3: 4 → 2 (NE02, NE05 removed).
  - No new flags.
- **Changed flags:**
  - NE02 and NE05: "no signs of sarcasm";
  - AM09: "no emojis or obvious signs of sarcasm".
- **Limitations:**
  - It is still keyword matching, so paraphrases without a sarcasm word are missed.
  - A negation more than 6 words before the sarcasm word is missed.
  - A bare probability report still counts as a sarcasm mention (GP02).
  - The manual assessment is assistant-made with owner review, not an independent annotation.
