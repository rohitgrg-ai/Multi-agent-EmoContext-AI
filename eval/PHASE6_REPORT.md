# Phase 6 — Advanced Evaluation Report

Status: **experiments complete. Human evaluation of responses: NOT PERFORMED.** An AI-generated (ChatGPT) rating of the
30 responses is reported separately in section 11 and is not human evaluation. Date: 2026-11-15.
Code under test: commit `4307450` (production unchanged during Phase 6). Model: Ollama 0.40.5, `gemma4:latest`
(8.0B, Q4_K_M, digest `c6eb396d…`), `think=False`, `temperature=0`, `num_predict=400`.

Labelling conventions used throughout:
- **Public label** — the label shipped with a public dataset (human-annotated by its authors). Agreement with it is
  *agreement with that dataset's annotators*, not proof that a system "understands" the post.
- **Assistant-coded** — a judgement made by the AI assistant (Claude) from the text alone. Not human ground truth.
- **Preliminary** — based on a small subset; no general claim is made from it.

---

## 1. Research questions

1. On independent public test data, does the LLM Context Agent detect sarcasm/irony better than the trained
   RoBERTa classifier, and does that hold for both sources separately?
2. On the same data, is the Context Agent's own emotion reading good enough to justify letting it override RoBERTa?
3. Where the Context Agent disagrees with public emotion labels, how much is genuine model error, how much is
   annotation disagreement, and how much is a taxonomy mismatch between the dataset and this project's guidelines?
4. In the full six-agent pipeline: does the Critic improve responses, are explanations faithful and consistent with
   the Context reading, and what does the system cost in latency and resources?

## 2. Data, sampling and tiers

Three evaluation tiers are kept separate everywhere; numbers from different tiers are never pooled.

| Tier | Data | Labels | Size |
|---|---|---|---|
| **T1** | Public test splits (`data/sarcasm_test.csv`, `natural_emotion_test.csv` = GoEmotions, `tweet_emotion_test.csv` = TweetEval-derived) | Public human labels, unmodified | 300 sarcasm + 280 emotion posts |
| **T2** | `eval/eval_dataset.csv`, rows reviewed by the project owner (guideline rev. 3) | Assistant draft, **human-reviewed** | 48 posts |
| **T3** | `eval/eval_dataset.csv`, remaining rows | Assistant draft, **not human-reviewed** — not ground truth | 62 posts |

**T1 sampling** (`eval/run_public_eval.py`, `random.Random(42)`):
- Sarcasm: 75 per (source × label) → iSarcasmEval 75 sarcastic + 75 not; SemEval-2018 irony 75 ironic + 75 not = 300.
- Emotion: 40 per class (7 classes = 280), 20 from tweets + 20 from GoEmotions where available; love has only 10
  compatible tweets (30 GoEmotions), surprise 17 (23 GoEmotions). Totals: GoEmotions 153, tweets 127.
- **Label-compatibility rules** (recorded in `public_eval.json`):
  - GoEmotions: only single-label rows whose *original* GoEmotions label is itself one of the seven names. Rows whose
    label was produced by this project's grouping (admiration, gratitude, annoyance, disappointment, …) are excluded.
  - Tweets: exclude rows derived from `disgust` (mapped to anger in training); co-labels optimism / pessimism /
    anticipation / trust are allowed because they are not among the seven emotions.
- **Integrity:** data MD5s `sarcasm_test 121b565d…`, `natural_emotion_test 1e57f7d3…`, `tweet_emotion_test 991c6425…`;
  unchanged before and after all Phase 6 runs. Public labels were never edited.
- **Overlap check** (exact text match after lower-casing and whitespace normalisation): 0 of the 580 sampled posts
  appear in any training, validation or pseudo-label file (`final.csv`, `text2.csv`, `*_train.csv`, `*_val.csv`,
  `sarcasm_emotion_pseudo.csv`), 0 in the 110-post eval set, and there are no duplicates inside the sample.
  Near-duplicates were not checked.

**T2/T3:** `eval_dataset.csv` frozen at MD5 `7fafa3bb3d99b5cf4737c99637f68139` (verified at the start of the run and
again after). T2 is biased towards hard cases and contains no `neutral`-category rows; T3 labels are the assistant's
drafts. Neither tier is a random sample of real traffic.

**What was run on each tier.**
- T1: RoBERTa pipeline (production `Predictor`) and the production Context Agent call (same client, system prompt,
  post-only input and schema). The Context Agent's raw `proposed_emotion` is kept for analysis even though production
  never uses it to change the label.
- T2/T3: the full production LangGraph pipeline with Gemma on, then again with Ollama off (`NullClient`).

## 3. Run record and integrity

| Run | Output | Records | Result |
|---|---|---|---|
| Public T1 (17:22) | `eval/results/public_eval.json` | 580 (300 sarcasm, 280 emotion) | Context JSON valid 580/580; Context call median 5.5 s |
| Pipeline attempt 1 (18:59) | none | — | **Killed at 19:28** when the controlling session ended; it was healthy (377 Ollama calls returned HTTP 200; the 378th returned HTTP 500 at the moment of shutdown) but the script only wrote at the end, so nothing was kept |
| Pipeline attempt 2 (19:45) | `eval/results/pipeline_eval.json` | 110 Ollama-on + 110 Ollama-off | Completed in one session, 1708 s, 0 failures |

After attempt 1, `eval/run_pipeline_eval.py` (and only that file) was made interruption-safe: one checkpoint file per
post and pass written atomically, resume by post ID, Ollama-on and Ollama-off results in separate directories,
infrastructure errors (connection, timeout, HTTP) never checkpointed as results, and environment checks that refuse
to resume with a different model, settings, dataset or commit. Model behaviour (an invalid-JSON reply) is still
measured exactly as before. A kill/corrupt/resume test on 5 posts passed before the full run. The final file has the
same format as before.

**Verification of `pipeline_eval.json`:** 110/110 Ollama-on and 110/110 Ollama-off records; no missing or duplicate
IDs; both lists in dataset order; 402/402 LLM calls succeeded (0 infrastructure failures, 0 invalid JSON); 0 entries in
`state.errors`; every record has all seven state sections; tiers 48 human-reviewed / 62 assistant-drafted; dataset MD5
matches the frozen value. Logs: `eval/results/pipeline_run.log`, `eval/results/ollama_serve.log`;
checkpoints: `eval/results/pipeline_eval_checkpoint/`.

## 4. T1 results — sarcasm and irony (public labels)

Reported **per source**, because the two datasets define the task differently (intended sarcasm vs. irony).
95% bootstrap CIs (2000 resamples, seed 42); McNemar is exact (binomial on discordant pairs).

| Source (n) | System | Precision | Recall | F1 [95% CI] | FPR |
|---|---|---|---|---|---|
| iSarcasmEval (150) | RoBERTa flag ≥ 0.90 (production) | 0.88 | 0.29 | 0.44 [0.32, 0.55] | 0.04 |
| | RoBERTa ≥ 0.50 (reference only) | 0.78 | 0.63 | 0.70 | 0.17 |
| | **Context Agent** | 0.97 | 0.76 | **0.85** [0.78, 0.91] | 0.03 |
| SemEval-2018 irony (150) | RoBERTa flag ≥ 0.90 | 0.83 | 0.47 | 0.60 [0.49, 0.69] | 0.09 |
| | RoBERTa ≥ 0.50 | 0.64 | 0.65 | 0.64 | 0.37 |
| | **Context Agent** | 0.84 | 0.51 | **0.63** [0.52, 0.73] | 0.09 |
| Both (300) | RoBERTa ≥ 0.90 | 0.85 | 0.38 | 0.53 [0.44, 0.60] | 0.07 |
| | Context Agent | 0.91 | 0.63 | 0.75 [0.69, 0.81] | 0.06 |

| Comparison (Context vs RoBERTa ≥ 0.90, accuracy) | Only Context right | Only RoBERTa right | p (McNemar) | F1 difference CI |
|---|---|---|---|---|
| iSarcasmEval | 38 | 2 | 1.5 × 10⁻⁹ | [+0.30, +0.53] |
| SemEval-2018 irony | 18 | 15 | 0.73 | [−0.07, +0.16] |
| Both | 56 | 17 | 5.3 × 10⁻⁶ | [+0.14, +0.31] |

**Finding.** The Context Agent's advantage is concentrated in iSarcasmEval (intended sarcasm, labelled by the
authors themselves). On SemEval irony there is **no significant difference**. The pooled figure is driven by
iSarcasmEval and should not be quoted without the per-source breakdown. Figure: `eval/results/figures/t1_sarcasm_f1.png`.

## 5. T1 results — emotion (public labels)

280 posts, 40 per class. Context Agent coverage 277/280: it returned `null` for **3 posts (2 anger, 1 neutral; all
tweets)**. Context accuracy is reported both ways: nulls counted wrong (denominator 280) and answered posts only
(denominator 277).

| System | n | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|---|
| RoBERTa (production final label) | 280 | **0.643** | 0.676 | 0.643 | **0.644** |
| Context Agent, nulls wrong | 280 | 0.386 | 0.562 | 0.386 | 0.363 |
| Context Agent, answered only | 277 | 0.390 | 0.562 | 0.390 | 0.364 |

McNemar (RoBERTa vs Context, nulls wrong): only Context right 24, only RoBERTa right 96, p = 2.2 × 10⁻¹¹;
accuracy difference CI [−0.33, −0.19].

**Per class (all 280; Context nulls excluded from its confusion rows, so anger support is 38 and neutral 39).**

| Class | RoBERTa P | R | F1 | Context P | R | F1 |
|---|---|---|---|---|---|---|
| anger | 0.49 | 0.75 | 0.59 | 0.38 | 0.42 | 0.40 |
| fear | 0.83 | 0.72 | 0.77 | 1.00 | 0.30 | 0.46 |
| joy | 0.52 | 0.68 | 0.59 | 0.35 | 0.68 | 0.46 |
| love | 0.82 | 0.70 | 0.76 | 1.00 | **0.07** | 0.14 |
| neutral | 0.58 | 0.47 | 0.52 | 0.23 | 0.44 | 0.30 |
| sadness | 0.67 | 0.72 | 0.70 | 0.47 | 0.68 | 0.56 |
| surprise | 0.82 | 0.45 | 0.58 | 0.50 | 0.15 | 0.23 |

**By source.**

| Source | n | RoBERTa acc | Context acc (nulls wrong) | Only Context / only RoBERTa right | p |
|---|---|---|---|---|---|
| GoEmotions | 153 | 0.739 | 0.353 | 7 / 66 | 3.8 × 10⁻¹³ |
| Tweets | 127 | 0.528 | 0.425 | 17 / 30 | 0.079 (not significant) |

Other checks: on the 51 posts where RoBERTa is uncertain (the condition the disabled override would use), RoBERTa
0.471 vs Context 0.333. When both systems agree (121 posts) they match the public label 69.4% of the time.

**Finding.** Context's emotion reading is far below RoBERTa's against public labels, mostly because it rarely
answers love, surprise or fear (recall 0.07 / 0.15 / 0.30) and over-uses joy, neutral and sadness. This **reverses the
preliminary 32-post result** from the agent-quality phase (Context 21/29 vs RoBERTa 15/29), which was too small and
too hard-case-biased to generalise from. It supports the current design: RoBERTa authoritative, override disabled.
The gap is large on GoEmotions and not significant on tweets. Figure: `eval/results/figures/t1_emotion_confusion.png`.

## 6. Why does Context disagree on love, surprise and fear? (assistant-coded)

> **All codes in this section are the AI assistant's judgements from the text. They are not human ground truth,
> and the public labels were not changed.** File: `eval/results/emotion_error_coding.csv` (120 rows = all 40 public
> posts per class; columns include the original label, both systems' outputs, code, category, rule, reason and
> `coding_basis`). Rules: `eval/code_emotion_errors.py` (codes fixed before tallying).

Codes and the three separate categories:

| Code | Category | Rule |
|---|---|---|
| C | correct | Context equals the public label |
| **TM** | 1 — potential taxonomy mismatch | love label on liking/enjoying a thing or activity; this project's guideline G2 calls that joy, and Context answered joy (love only) |
| **AD** | 2 — annotation disagreement or ambiguity | the public label is not clearly supported by the text alone (idioms, others' feelings described, irony, incoherent text) |
| **MIX** | 2 — annotation disagreement or ambiguity | the labelled emotion and another emotion are both explicit; a single label cannot hold both |
| **ME** | 3 — genuine model error | the labelled emotion is clearly expressed and Context's label is wrong |

| Public label (n = 40 each) | C | TM | AD | MIX | ME | Context wrong | RoBERTa right on ME |
|---|---|---|---|---|---|---|---|
| love | 3 | 13 | 19 | 0 | 5 | 37 | 4/5 |
| surprise | 6 | — | 19 | 3 | 12 | 34 | 7/12 |
| fear | 12 | — | 19 | 2 | 7 | 28 | 6/7 |

**Love, split by what is loved** (assistant-coded subtypes):

| Subtype | n | Context = love | Context = joy | RoBERTa = love |
|---|---|---|---|---|
| Affection (people, animals, God) | 7 | 3 | 3 | 6 |
| Enjoyment (things, activities, content) | 14 | 0 | 13 | 13 |
| Unsupported by the text (= AD) | 19 | 0 | 2 | 9 |

- *Potential taxonomy mismatch* — 13 of Context's 37 love "errors" are enjoyment posts labelled love, e.g. L10
  "Gotta love that bison" and L19 "I love your art style, that looks fantastic!". Context answered joy, which is what
  guideline G2 prescribes. These are disagreements about what love means, not misreadings.
- *Genuine error remains* — on affection posts, where love is clearly correct under our own guidelines, Context got
  3/7 against RoBERTa's 6/7 (e.g. L00, divine love read as joy). Preliminary: n = 7.
- *Surprise* (no taxonomy explanation applies): 12 genuine errors, Context answering neutral 5, sadness 4, joy 2,
  anger 1. Examples: S23 "Can't believe [NAME] has been in the league that long..." and S24 "That's a surprise from
  this guy." — both read as neutral although surprise is explicit.
- *Fear*: 7 genuine errors, 5 of them read as sadness, e.g. F03 "I never dread.... I'm dreading😣😲👎" and F16
  "still trembling". F34 "I want to so bad it hurts. I guess I'm just scared." is coded MIX (fear and sadness both
  explicit). Pattern: Context reads distress or realisation as sadness.
- *Annotation disagreement* — 19 posts per class were judged not clearly supported by the text (e.g. L17
  "would love to have a word with you" as an idiom; F29 "I'm afraid" meaning regret; F02 "life is a nightmare" as a
  metaphor). RoBERTa matches the public label on 9/19, 6/19 and 10/19 of these.

**How to read this.**
- Of Context's 99 wrong answers on these three classes: 13 potential taxonomy mismatch, 62 annotation
  disagreement/ambiguity (57 AD + 5 MIX), **24 genuine model errors** (5 love, 12 surprise, 7 fear).
- Agreement with a public label is not ground-truth understanding. RoBERTa was trained on data that follows the same
  annotation conventions as these test sets, so part of its agreement may reflect learning those conventions. That
  is a **possible limitation** of using public labels, not a demonstrated effect; this study cannot separate the two.
- The AD rate (19/40 in every class) is the assistant's judgement and is itself uncertain; it should be
  re-checked by a human before being cited as a dataset-noise estimate.

## 7. T2 and T3 results — full pipeline on the eval set

Final emotion equals RoBERTa's label on 110/110 posts (override disabled, as designed). Denominators vary because
rows without a single label in a field (e.g. ambiguous posts) are excluded from that metric.
**T2 is preliminary (small, hard-case-biased). T3 labels are assistant drafts, not ground truth.**

| Metric | T2 human-reviewed (48) | T3 assistant-drafted (62) |
|---|---|---|
| Emotion: final (= RoBERTa) accuracy / macro-F1 | 0.545 / 0.347 (n = 33) | 0.823 / 0.676 (n = 62) |
| Emotion: TF-IDF baseline accuracy (non-neutral) | 0.375 (n = 32) | 0.348 (n = 46) |
| Sentiment: final / TF-IDF accuracy | 0.784 / 0.297 (n = 37) | 0.855 / 0.387 (n = 62) |
| Sarcasm F1: RoBERTa ≥ 0.90 / Context | 0.846 / 1.000 (n = 38) | 0.733 / 1.000 (n = 62) |
| Sarcasm McNemar (only Context / only RoBERTa right) | 4 / 0, p = 0.125 | 8 / 0, p = 0.008 |
| Intent accuracy | 0.459 (n = 37) | 0.887 (n = 62) |
| Needs-support: precision / recall | 0.20 / 1.00 (n = 44; 2 TP, 8 FP) | 0.72 / 1.00 (n = 62; 13 TP, 5 FP) |

Per-class emotion supports in T2 are 1–13 posts (e.g. joy 6, neutral 1, surprise 1), so per-class figures are not
interpreted. Main T2 error patterns: intent complain→vent (9 posts); support flagged on 8 non-support posts.
**Context Agent's alternative emotion vs RoBERTa, per tier.** Counted only where exactly one of the two matches the
row's label; posts where both match, or both miss, are not counted.

| Tier | Labelled posts | With a Context alternative | Alternative right, RoBERTa wrong | Alternative wrong, RoBERTa right |
|---|---|---|---|---|
| T2 | 33 | 20 | 9 | 8 |
| T3 | 62 | 18 | 7 | 8 |

- *T2*: 48 custom posts whose labels were drafted by the assistant and **reviewed by the project owner**, selected
  with a bias towards difficult cases.
- *T3*: 62 posts whose labels are **assistant drafts, not human-reviewed**. They are not human ground truth, so
  agreement with them shows agreement with the assistant, not correctness.
- Neither tier shows the alternative beating RoBERTa: 9 vs 8 in T2, 7 vs 8 in T3. The counts are small and were not
  tested.
- The two tiers are not combined, because their labels have different provenance and are not equivalent evidence.

Figure: `eval/results/figures/t2_t3_emotion_confusion.png`.

The perfect Context sarcasm scores on T2/T3 contrast with T1 (F1 0.63–0.85): these posts were written or selected
with clear cues, so the T1 figures are the better estimate of real performance.

## 8. Critic, faithfulness and Response–Context consistency (all 110 posts)

**Critic activity.** 56 posts reached the LLM review; 16/110 (14.5%) were revised (15 because the LLM review raised an
issue, 1 because a rule failed); all 16 were approved after the single revision.

**Rule checks across the revision:** fixed 1 (`explanation_sarcasm_level_matches`, SS02), introduced 0, unchanged 0.
The deterministic rule checks therefore measure only 1 of the 16 revisions.

**What the 15 LLM-triggered revisions did** (assistant-judged from the explanation before and after; preliminary):
- 2 clearly worse:
  - SS08 dropped a correct sarcasm reading ("the classifier determined the overall tone as joy").
  - AM12 ended by saying the writer "feels affection or warmth" about late notice.
- 1 triggered by a false Critic claim: OS06, "clapping emoji not present", although 👏 is in the post.
- The rest were rephrased with no material change. In particular:
  - GP03, NE12 and AM08 were flagged for contradicting the Context reading;
  - AM02 was flagged for misinterpreting the sarcasm probability.
  All four **still contradict the Context reading after revision**.
- **What the Critic's feedback asked for: all 15 LLM reviews classified** (assistant classification of the original
  issue texts, `phase6_scores.json` → `critic.details[].pass1_issues`).
  - Each review is assigned one *primary* category: the substantive issue it raises. The 7 primary categories
    therefore sum to 15.
  - Overlaps are listed below the table. Denominator: the 15 reviews that triggered a revision. The other 41 LLM
    reviews raised no issue and are not classified here.

  | Primary category | Reviews | n | What the issue text asks for |
  |---|---|---|---|
  | A. Towards the classifier's emotion label | SS01, SS14, AM01, AM12 | 4 | stop "focusing on sarcasm" and keep to the assigned emotion (love/joy), on posts the Context Agent reads as sarcastic |
  | B. Self-contradictory | SS08, SS09, AM03, AM07 | 4 | says the draft "contradicts the classifier's emotion" by stating that same emotion |
  | C. Towards the literal Context reading | GP03, NE12, AM08 | 3 | remove a sarcasm/irony reading that contradicts a literal Context reading |
  | D. Against an inference from the sarcasm probability | AM02 | 1 | a high sarcasm probability does not by itself mean the writer meant the opposite (Context reading is literal) |
  | E. Towards the sarcastic reading | SS13 | 1 | do not present joy when the Context reading and sarcasm probability indicate sarcasm |
  | F. Towards the classifier's low sarcasm probability | AM05 | 1 | do not follow the sarcastic Context reading because the classifier's sarcasm probability is low |
  | G. False factual claim about the post | OS06 | 1 | says the clapping emoji is absent; it is present |
  | **Total** | | **15** | |

  Overlaps and secondary issues:
  - **AM02** is primary D, but its first issue uses the category-B wording ("contradicts the classifier's emotion by
    stating … sadness when the classifier's top emotion is sadness"). Self-contradictory wording therefore appears
    in **5 of 15** reviews: 4 primary B plus AM02.
  - **GP03** is primary C. Its second issue misstates the classifier's emotion: it calls "not genuinely happy" a
    contradiction, but the classifier's label was anger.
  - **SS01** (primary A) has a second issue about the reply: it apologises for a delay that was not the writer's
    fault.
  - **SS14** (primary A) has a second "issue" that is not a problem at all ("the draft reply is appropriate").
  - **A and F both defer to the classifier**: A to its emotion label, F to its sarcasm probability. Together, 5 of 15.
  - **C, D and E all move the explanation towards the Context Agent's reading** (literal in C and D, sarcastic in E).
    Together, 5 of 15.

  Summary over the 15 reviews:
  - 5 pushed towards the classifier's signal (A + F);
  - 5 pushed towards the Context reading (C + D + E);
  - 4 were self-contradictory (B), with the same wording also in AM02;
  - 1 made a false factual claim (G).
  The feedback does not consistently favour either source, and a third of it (5/15) is self-contradictory in at least
  one issue.
- The single rule-triggered fix (SS02) removed an inaccurate "high sarcasm probability" claim but introduced an
  unverifiable "high probability for love" claim.

**P1 faithfulness checks on final explanations:** 0/110 flagged.
Known gap: P1 cannot check confidence claims about the emotion.

**Response–Context consistency.**
- The automatic regex check flags 9/110 explanations that mention sarcasm or irony when Context reads the post as
  literal.
- On inspection (assistant), 5 are genuine contradictions: GP03, GN03, NE12, AM02, AM08. All have RoBERTa
  P(sarcasm) ≥ 0.64 while Context says literal; the explanation followed the classifier's probability.
- The other 4 are regex false positives (GP02, NE02, NE05, AM09): negations such as "no signs of sarcasm" are not
  recognised.
- The scorer's numbers are reported as produced. The scorer was not changed.

## 9. Latency, resources and failures (110 posts, Gemma on)

| Measure | Value |
|---|---|
| End-to-end latency per post | median 14.8 s, mean 15.4 s, p95 22.8 s, max 24.6 s |
| Median per LLM call | Context 5.1 s, Intent 3.5 s, Response 4.6 s, Critic review 2.7 s |
| LLM calls per post | mean 3.65 (3 calls: 53 posts, 4: 42, 5: 15) |
| JSON success | 402/402 |
| Agent fallbacks with Gemma on | 0 (Context, Intent, Response) |
| Ollama off (`NullClient`) | median 27 ms, max 41 ms per post; final emotion identical on 110/110 |
| Memory | free 37% → 33% (min 31%); swap 4219 → 3883 MB; `ollama ps`: gemma4 3.2 GB loaded, 100% GPU, context 4096 |
| Failures | 0 in the completed run; 1 earlier run lost to session termination (section 3) |

Figure: `eval/results/figures/pipeline_latency.png`.

## 10. Human evaluation — NOT PERFORMED

**No human evaluation of response quality was carried out in Phase 6.**

- A blinded sheet was prepared: `eval/response_rating_sheet.csv` and `.xlsx`, rubric `eval/RATING_RUBRIC.md`,
  instructions `eval/RATING_INSTRUCTIONS.md`.
  - 30 responses: 4 per category plus 2 extra revised posts (seed 42), 16 T2 and 14 T3, 7 revised by the Critic.
  - After an earlier message disclosed the row numbers of the revised responses, the order was re-randomised from
    operating-system entropy and the key remapped (`eval/reshuffle_rating_sheet.py`).
- The completed workbook that came back was filled by **ChatGPT**, not by the project owner. The owner confirmed
  this on 2026-11-15, after the file name (`…_ai_assessed.xlsx`) and every comment ("AI assessment: …") pointed to
  it.
- Those ratings are therefore reported only as an AI assessment (section 11). They are not used anywhere in this
  report as human feedback.
- **The blinding of this sheet is now broken.** The AI-filled sheet was unblinded with the key, and section 11
  names items. A future human evaluation needs a fresh random order, and ideally a rater who has not read sections
  8 and 11.
- Preserved unchanged:
  - the blank blinded CSV and the answer key `eval/results/rating_key.json`;
  - `eval/response_rating_sheet.xlsx`, which now contains the ChatGPT scores entered in place;
  - the original order in `eval/archive/rating_order_v1/`.

## 11. AI-Assessed Response Quality (Not Human Evaluation)

> **This is an AI-evaluated assessment of an AI-generated system. It is not independent validation, not human
> evaluation, and not evidence of human satisfaction.**
>
> - All 30 scores and comments were produced by ChatGPT.
> - The ChatGPT model version, prompt, settings and the material it was shown are unknown, so the assessment
>   cannot be reproduced.
> - This is the LLM-as-judge set-up the Phase 6 plan excluded for evaluation; it is reported only for transparency.

**Source and handling**
- Source: a byte-for-byte copy of the returned workbook, `eval/results/ai_assessed_ratings_chatgpt.xlsx`.
- It passed the same validation as a human sheet would: 30/30 rows rated, every score an integer 1–3, a comment on
  every row with a 1.
- It was then unblinded with the key (`eval/score_ai_assessed_ratings.py`). Scores are as entered: none changed or
  imputed.
- Statistics are descriptive only. Every row is labelled `AI-generated by ChatGPT (not human evaluation)`.

**Overall (n = 30; scale 1 = poor, 2 = acceptable, 3 = good)**

| Criterion | What it judges | Mean | Median | Scores of 1 / 2 / 3 |
|---|---|---|---|---|
| Empathy | suggested reply | 2.80 | 3 | 0 / 6 / 24 |
| Relevance | suggested reply | 2.80 | 3 | 1 / 4 / 25 |
| Consistency | explanation vs Context reading | 2.50 | 3 | 5 / 5 / 20 |
| Faithfulness | explanation vs post and system labels | 2.50 | 3 | 5 / 5 / 20 |

**Pattern in the AI scores.** Consistency and faithfulness are identical on all 30 rows, and empathy equals
relevance on 28 of 30. The AI rater did not separate these criteria, so the four columns are effectively two
measurements (reply quality and explanation quality). Every comment begins "AI assessment:".

**Revised vs not revised by the Critic** (descriptive; see caveats)

| Group | n | Empathy | Relevance | Consistency | Faithfulness | Rows with any 1 |
|---|---|---|---|---|---|---|
| Not revised | 23 | 2.91 | 2.91 | 2.78 | 2.78 | 1 |
| Revised | 7 | 2.43 | 2.43 | 1.57 (median 1) | 1.57 (median 1) | 4 |

This comparison **cannot be read as an effect of the Critic**:
- *Selection bias.* Posts are revised because the Critic found a problem, so revised posts are harder by
  construction. 3 of the 7 revised posts are from the "ambiguous" category, against 1 of the 23 unrevised.
- *No before/after.* Only the final, revised response was rated, never the draft it replaced, so the effect of the
  revision itself is not measured.
- *Small sample.* n = 7, and the judge is an AI.

**By tier** (T2 = human-reviewed labels, T3 = assistant-drafted; tier describes the post's label source, not the
rater)

| Tier | n | Empathy | Relevance | Consistency | Faithfulness |
|---|---|---|---|---|---|
| T2 | 16 | 2.69 | 2.69 | 2.31 | 2.31 |
| T3 | 14 | 2.93 | 2.93 | 2.71 | 2.71 |

T2 contains the ambiguous posts and most of the revised ones, so this mirrors the composition above.

**By category** (n = 4–5 each, so differences of a few points are not meaningful)
- *Ambiguous* (4) scored lowest: empathy 2.00, relevance 2.00, consistency 1.50, faithfulness 1.50.
- *Obvious sarcasm* (4) and *support needed* (4) scored 3.00 on every criterion.
- *Genuine negative* (4), *neutral* (4) and *subtle sarcasm* (5) scored 2.4–3.0.
- *Genuine positive* (5) scored 2.20 on consistency and faithfulness.

**The 5 responses with a score of 1** (AI comments summarised):

| ID | Category | Revised | AI-assessed problem |
|---|---|---|---|
| SS08 | subtle sarcasm | yes | explanation reports joy despite a sarcastic Context reading |
| GP03 | genuine positive | yes | explanation reads anger/sarcasm on a literal, affectionate post |
| GP09 | genuine positive | no | explanation says sadness while the Context reading describes happiness |
| AM02 | ambiguous | yes | explanation relies on a high sarcasm probability against a literal Context reading |
| AM01 | ambiguous | yes | reply refers to a reviewer and problems not in the post (relevance 1) |

- *Overlap with the assistant's analysis.* SS08, GP03 and AM02 are the same responses the assistant flagged in
  section 8 (one revision made worse; two genuine Response–Context contradictions).
- *Not independent confirmation.* Two AI systems agreeing is not independent confirmation; both may share the same
  biases.
- *New items.* GP09 and AM01 were not identified by the automatic checks.

**What this section can and cannot support**
- It **can** serve as a list of candidate failure cases for a human to inspect: Response–Context contradictions on
  posts where the classifier's sarcasm probability or emotion disagrees with the Context reading.
- It **cannot** support any claim about how people perceive the responses: empathy, helpfulness or satisfaction.

## 12. Limitations

- **T1:**
  - Public labels carry annotator disagreement.
  - Agreement with them is not understanding, and possible convention-learning by RoBERTa (section 6) cannot be
    separated from genuine skill.
  - Only label-compatible rows were used, so the sample is not the full test distribution.
  - Love and surprise draw mostly on GoEmotions because few compatible tweets exist.
- **Taxonomy analysis:** single coder (the AI assistant), no inter-rater agreement; 40 posts per class; the
  affection subset is n = 7.
- **T2:** 48 hard-case-biased rows, no neutral category, small per-class supports — preliminary only.
- **T3:** assistant-drafted labels; agreement with them is not evidence of correctness.
- **Critic revision analysis** is the assistant's qualitative judgement on 16 posts.
- **Scorer:** the automatic consistency check is a regex with known false positives.
- **Overlap check:** exact-match only.
- **Setup:** one hardware setup, one model, temperature 0 — latency and outputs may differ elsewhere.
- **No human evaluation of response quality.** The only rating of the 30 responses is an AI assessment by
  ChatGPT (section 11): not independent, not reproducible, and with criteria not separated by the AI rater.
- **Known code gaps (not changed):**
  - a failed Critic LLM review is not added to `errors`;
  - P1 cannot verify emotion-confidence claims;
  - the scikit-learn pickle version warning (trained with 1.6.1, loaded with 1.9.1).

## 13. Conclusions

1. **Sarcasm:** the Context Agent clearly outperforms RoBERTa's 0.90 flag on intended sarcasm (iSarcasmEval F1 0.85
   vs 0.44), but not on SemEval irony (0.63 vs 0.60, not significant). The benefit is source-specific.
2. **Emotion:** RoBERTa is far better than the Context Agent against public labels (macro-F1 0.64 vs 0.36). Keeping
   RoBERTa authoritative with the override disabled is supported by the evidence.
3. **Context's emotion errors** are a mix of three things:
   - a taxonomy difference on love (13/40 posts);
   - assistant-judged label ambiguity;
   - genuine weaknesses: surprise read as neutral or sadness, fear read as sadness, weaker on affection.
4. **Critic:**
   - its LLM review mostly rephrases;
   - in 2 of 15 cases it made explanations worse;
   - the direction of its feedback is inconsistent. Of the 15 reviews that triggered a revision (section 8):
     - 5 pushed towards the classifier's signal (4 its emotion label, 1 its sarcasm probability);
     - 5 pushed towards the Context Agent's reading;
     - 4 were self-contradictory (the same wording appears in a 5th);
     - 1 made a false factual claim;
   - it did not resolve the Response–Context contradictions it flagged (GP03, NE12, AM08), or AM02's misread
     sarcasm probability.
5. **Practicality:** about 15 s per post with 3–5 local LLM calls, no JSON failures, and a 27 ms fallback path that
   returns the same final emotion.
6. **Response quality as judged by people is unknown.**
   - The planned human evaluation was not performed.
   - An AI assessment (ChatGPT) rated replies highly (empathy and relevance 2.80/3) and explanations lower
     (2.50/3). Its 5 lowest-rated responses are mostly Response–Context contradictions.
   - This is an AI's opinion of an AI system: it is useful for finding failure cases, but it is not evidence of
     human satisfaction.

## 14. Recommendations (for approval — nothing has been changed)

1. Keep RoBERTa authoritative and `ENABLE_EMOTION_OVERRIDE` off.
2. Use the Context Agent for what it does well: its sarcasm reading. Consider letting the explanation follow the
   Context reading for sarcasm rather than RoBERTa's sarcasm probability (this would address GP03, GN03, NE12, AM02,
   AM08).
3. Revisit the Critic's LLM-review instruction:
   - its feedback is self-contradictory in 5 of 15 reviews;
   - it pushes in opposite directions on different posts: towards the classifier's signal in 5 reviews and towards
     the Context reading in 5 (section 8);
   - one review made a false claim about the post.
   Clarify how "consistent with the classifier's emotion" should apply when the Context reading is sarcastic, and
   re-measure on the same 110 posts before and after.
4. Investigate the needs-support false positives (T2 precision 0.20) and the complain/vent intent boundary.
5. Measurement fixes:
   - add a negation pattern ("no signs of sarcasm") to the scorer's consistency check;
   - record failed Critic reviews in `errors`;
   - extend P1 to emotion-confidence claims.
6. Have a human re-check a sample of the assistant's AD/TM codes before citing the taxonomy analysis as anything
   more than preliminary.
7. Carry out the 30-response human evaluation before making any claim about perceived response quality:
   - a fresh random order (this one has been unblinded);
   - a human rater who has not read sections 8 and 11;
   - optionally a second rater, to measure agreement.
   Use the AI-assessed failure cases (section 11) only as a list for humans to inspect, not as results.

## 15. Files

| Path | Content |
|---|---|
| `eval/results/public_eval.json` | T1 raw results (580) |
| `eval/results/pipeline_eval.json` | T2/T3 raw results (110 + 110) |
| `eval/results/pipeline_eval_checkpoint/` | per-post checkpoints, `environment.json`, `sessions.json` |
| `eval/results/pipeline_run.log`, `eval/results/ollama_serve.log` | run logs |
| `eval/results/phase6_scores.json` | all scores in this report |
| `eval/results/emotion_error_coding.csv`, `emotion_error_summary.json` | assistant-coded taxonomy analysis |
| `eval/results/figures/*.png` | 4 charts |
| `eval/response_rating_sheet.csv` / `.xlsx`, `eval/RATING_RUBRIC.md`, `eval/RATING_INSTRUCTIONS.md` | blinded sheet, rubric and instructions (the `.xlsx` now holds the ChatGPT scores entered in place; the `.csv` is blank) |
| `eval/results/rating_key.json` | answer key |
| `eval/results/ai_assessed_ratings_chatgpt.xlsx`, `.csv`, `ai_assessed_scores_chatgpt.json` | **AI-generated (ChatGPT) ratings — not human evaluation** (section 11) |
| `eval/archive/rating_order_v1/` | sheet, workbook and key in the original order, before re-randomisation |
| `eval/run_public_eval.py`, `run_pipeline_eval.py`, `score_phase6.py`, `plot_phase6.py`, `make_rating_sheet.py`, `make_rating_workbook.py`, `reshuffle_rating_sheet.py`, `score_ai_assessed_ratings.py`, `code_emotion_errors.py` | scripts |
