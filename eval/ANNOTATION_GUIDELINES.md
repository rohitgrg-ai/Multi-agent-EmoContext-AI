# Annotation guidelines and label recommendations (revision 3)

**Status: proposal for human review.** Nothing has been applied. `eval/eval_dataset.csv` is unchanged. The
decision sheet `eval/DECISION_SHEET.md` separates final decisions from changes still awaiting a human decision.
Recommendations use the post text and these rules only. RoBERTa and Gemma predictions were **not** used.

Label from the post alone. When the rules do not settle a label, use `uncertain` (sarcasm, needs_support) or
leave it blank (sentiment, emotion, intent). Blank and `uncertain` values are excluded from metrics.

**Revision 2:** G1 no longer equates gratitude with love; E3 says when to use `neutral`; I1 no longer requires a
blamed person; needs_support describes textual indicators, not a clinical judgement. **Revision 3:** N1 requires
ongoing distress or meaningful impairment (ongoing feelings alone do not qualify); AM06 and GN06 were decided
by the reviewer.

## 1. Emotion

The seven labels are the model's taxonomy (`src/model.py`). In the training data (`src/build_data.py`) the
original labels were grouped as follows, which is why the definitions below look the way they do:

| Label | Training data grouped under it | Use when the main feeling expressed is… |
|---|---|---|
| anger | anger, annoyance, disgust, disapproval | annoyance, frustration, irritation, resentment, disgust |
| fear | fear, nervousness | worry, nervousness, dread about what may happen |
| joy | joy, amusement, excitement, relief, pride | happiness, excitement, pride, relief about events, outcomes or experiences |
| love | love, caring, gratitude, admiration | affection, warmth or care towards a person, group or animal |
| neutral | GoEmotions "neutral"; tweets with no emotion label | **no emotion is expressed** |
| sadness | sadness, grief, disappointment, remorse | disappointment, loss, grief, hurt, loneliness, hopelessness |
| surprise | surprise | the main point is that something was unexpected |

- **E1** Label the dominant emotion. Note a strong second emotion in `note`.
- **E2** Annoyance or frustration is **anger**; disappointment, loss or helplessness is **sadness**; worry about a
  future outcome is **fear**. This follows the training grouping above.
- **E3 Neutral vs blank.** Use **neutral** when the text expresses no emotion: facts, plans, schedules, routine
  questions ("The lecture has been moved to room 204."). Leave emotion **blank** when a feeling *is* expressed but
  does not fit one of the seven (boredom, tiredness, resignation, embarrassment, confusion) or is too mixed to
  name. Neutral is a claim that no emotion is present; blank says one is present but cannot be labelled. The
  training data also drops such feelings rather than calling them neutral.
- **Sarcasm:** label the emotion the writer actually feels, not the literal words.

## 2. Appreciation, happiness and affection: joy vs love

Gratitude is not automatically love. Decide by what the post emphasises.

- **G1 love:** warmth, affection or attachment towards the people or animal ("I love you more every day",
  "she is already asleep on my lap", "I love spending Sunday mornings with my grandma").
- **G2 joy:** happiness about an outcome, event, experience or service, including thanks whose point is the good
  outcome ("Finally finished my thesis", "they fixed the bug within an hour. Great support team!").
- **G3** When happiness and warmth are equally present ("you made my day ❤️"), keep the existing label and note
  the alternative; do not change it.
- **Taxonomy note:** the training data grouped gratitude and admiration under love. Where this guideline labels an
  appreciation post as joy and the model predicts love, the disagreement may reflect the taxonomy, not a model
  error. The evaluation report should say so for those rows.

## 3. Intent

- **I1 complain:** the post expresses dissatisfaction about an identifiable person, organisation, product,
  service or situation. A named culprit is **not** required. Examples: "The airline lost my luggage and nobody
  will answer the phone"; "My phone screen cracked on the first day I bought it"; "I just love it when my phone
  dies at 2%"; "Someone keyed my car in the parking lot last night".
- **I2 vent:** the post centres on the writer's own feelings or state rather than on what went wrong, and asks
  for nothing. Examples: "I miss my grandma every single day"; "Failed my maths exam even though I studied for
  weeks"; "My parents fight every night and I'm scared to go home".
- **I3 seek_help:** the post asks for help, advice or support, explicitly or through a direct question about the
  writer's problem. Examples: "Can someone please talk to me, I'm not okay right now"; "Is it normal to cry every
  night for weeks? Asking for myself."; "I've been having panic attacks before every class and I don't know what
  to do".
- When a post fits both complain and vent, choose the one the post spends most words on; if they are even, keep
  the existing label.
- **I4** celebrate (announcing an achievement or happy event), other (sharing an everyday moment or feeling),
  inform (a factual statement), ask (a factual question not about distress), joke (humour is the main purpose).

## 4. Needs support (textual indicators, not a clinical assessment)

This field records **what the text says**. It is not a judgement about the writer's mental health and must
not be read as one.

- **N1 yes:** the text indicates **ongoing distress** or **meaningful impairment**, through at least one of:
  distress described as continuing ("everything feels hopeless lately", "cry every night for weeks"); impaired
  daily functioning (not sleeping, not eating, cannot leave the house, cannot focus); hopelessness or
  worthlessness ("maybe I'm just not good enough"); isolation ("I have no one"); feeling unsafe at home; or a
  direct plea for someone to talk or help. **Ongoing feelings alone do not qualify**: "I miss my grandma every
  single day" describes a lasting feeling, not distress or impairment, so it is N3 (no) unless the text adds
  such an indicator.
- **N2 uncertain:** the text describes a serious event or intense fear (bereavement, surgery, hospital results,
  a frightening incident) but contains none of the N1 indicators.
- **N3 no:** everyday stress or annoyance with none of the N1 indicators.

## 5. Sarcasm

- **S1 yes:** the literal words say the opposite of the evident meaning, and the post itself shows it (praise
  for a clearly bad event, "said no one", "oh wait", a mismatched emoji). **no:** the post is sincere.
- **S2** Irony that only expects bad luck ("of course it's raining") is not enough for `yes`; use `uncertain`
  unless S1 clearly applies.
- **S3 uncertain:** sincere and sarcastic readings are both plausible from the text alone.

## Decision types

- **definite correction:** the current label contradicts the guideline.
- **reasonable alternative:** the guideline favours a different label, but the current one is defensible.
- **insufficient context:** the text cannot settle the label; keep or set `uncertain`/blank.
- **keep:** the current label follows the guideline.

## Summary under revision 3

- Rows reviewed: **48** (the 47 questionable rows + GN06 edge case); fields assessed: **67**.
- Labels that would change: **10** across **8** rows (AM06, AM07, GP07, SN08, SN14, SS04, SS06, SS13).
- By field: emotion 5, intent 2, needs_support 1, sentiment 2. By decision: definite correction 2, final decision (reviewer) 2, insufficient context 2, reasonable alternative 4.
- No sarcasm labels change.

## All reviewed rows (47 + GN06)

Existing labels are copied from `eval/eval_dataset.csv` as sentiment / emotion / sarcastic / intent / needs_support.

| ID | Post | Existing labels | Ambiguity | Field | Recommended | Decision | Rule | Confidence | Reason |
|---|---|---|---|---|---|---|---|---|---|
| GP05 | Thank you all so much for the birthday wishes, you made my day ❤️ | positive / love / no / other / no | Thanks that mix happiness at a kind gesture ('you made my day') with warmth (❤️). | emotion | love | keep | G1, G3 | low | Happiness (joy) and warmth towards friends (love) are equally present, so the existing label is kept; joy is a reasonable alternative. |
| GP07 | Just adopted a rescue cat and she is already asleep on my lap | positive / joy / no / other / no | Affection for a pet; also announces a happy event. | emotion | love **(change)** | reasonable alternative | G1 | medium | The post centres on warmth towards an animal (asleep on my lap), which is affection; joy remains defensible. |
|  |  |  |  | intent | celebrate **(change)** | reasonable alternative | I4 | medium | 'Just adopted' announces a happy event. |
| GP09 | Coffee with old friends after five years. Missed this so much. | positive / joy / no / other / no | Reunion mixed with nostalgia ('Missed this so much'). | emotion | joy | keep | G2 | medium | The main feeling is happiness about the reunion; the nostalgia is secondary. |
| GP11 | Got a scholarship for my master's, still can't believe it | positive / joy / no / celebrate / no | Joy with surprise ('still can't believe it'). | emotion | joy | keep | E1 | medium | Label the dominant emotion; the post announces good news. |
| GP15 | Wow, they actually fixed the bug I reported within an hour. Great support team! | positive / joy / no / other / no | Sincere praise written with sarcasm-like markers ('Wow', 'actually'). | sarcastic | no | keep | S1 | high | A concrete good outcome and praise; nothing in the post contradicts it. |
|  |  |  |  | emotion | joy | keep | G2 | medium | Appreciation of a fast fix is happiness about an outcome. Note: the training taxonomy maps admiration to love. |
| GN01 | My dog passed away this morning | negative / sadness / no / vent / uncertain | Grief; the text gives no indicator of a support need either way. | needs_support | uncertain | insufficient context | N2 | high | A serious event is described, but none of the N1 indicators appear in the text. |
| GN03 | Missed my train by ten seconds and now I'm late for the exam | negative / anger / no / vent / no | Frustration at a near miss mixed with worry about the exam. | emotion | anger | keep | E2 | medium | The dominant reaction is frustration (annoyance maps to anger); fear is a reasonable second reading. |
| GN04 | I'm so nervous about my surgery next week | negative / fear / no / vent / uncertain | Pre-surgery nerves. | needs_support | uncertain | keep | N2 | high | A serious event and fear are described; no N1 indicator appears. |
| GN11 | I heard footsteps outside my window at 2am and I'm terrified | negative / fear / no / vent / uncertain | Fear at 2am; no request is made. | needs_support | uncertain | keep | N2 | medium | Intense fear about a single event; no N1 indicator (it is not stated to be ongoing or at home). |
|  |  |  |  | intent | vent | keep | I2 | medium | The post centres on the writer's fear and asks nothing. |
| GN15 | My phone screen cracked on the first day I bought it | negative / sadness / no / complain / no | New phone screen cracked. | intent | complain | keep | I1 | medium | Dissatisfaction with an identifiable product failure; a named culprit is not required. |
|  |  |  |  | emotion | sadness | keep | E2 | low | Disappointment maps to sadness; annoyance (anger) is equally defensible. |
| OS08 | Thanks, autocorrect, I definitely meant to type 'duck' 🙄 | negative / anger / yes / joke / no | Playful self-aware complaint. | intent | joke | keep | I4 | medium | Humour is the main purpose. |
|  |  |  |  | emotion | anger | keep | E2 | medium | Mild annoyance maps to anger. |
| SS04 | Well, I guess sleep is optional when the assignment is due tomorrow | negative / anger / yes / vent / no | Self-deprecating irony about losing sleep. | emotion | (blank) **(change)** | insufficient context | E3 | medium | A feeling is expressed (resigned stress), so neutral does not fit; none of the seven labels clearly fits, so blank. |
|  |  |  |  | sarcastic | yes | keep | S1 | medium | 'sleep is optional' says the opposite of what the writer believes. |
| SS06 | Clearly the best use of my Saturday was reading the terms and conditions | negative / anger / yes / joke / no | Ironic boredom. | emotion | (blank) **(change)** | definite correction | E3 | medium | Boredom is expressed, so not neutral; boredom is outside the seven labels and the training taxonomy drops it, so blank. |
| SS12 | Lovely weather for a picnic, said no one during this thunderstorm | negative / anger / yes / joke / no | 'said no one' meme about bad weather. | emotion | anger | keep | E2 | low | Mild annoyance at the weather; sadness (disappointment) is a reasonable alternative. |
|  |  |  |  | intent | joke | keep | I4 | medium | A meme format; humour is the purpose. |
| SS13 | Sure, I'll just finish a semester's worth of work in one weekend, no problem | negative / anger / yes / vent / no | Overwhelmed by workload, framed sarcastically. | emotion | fear **(change)** | reasonable alternative | E2 | medium | Dread about an impossible task ahead is worry about the future (fear); anger fits only annoyance. |
| SS16 | What a productive day, I reorganised my desk instead of studying | negative / (blank) / yes / joke / no | Self-mocking procrastination. | emotion | (blank) | keep | E3 | high | A feeling is implied but not one of the seven; keep blank. |
| AM01 | Well, that went exactly as planned. | (blank) / (blank) / uncertain / (blank) / no | Sincere or sarcastic depending on events not described. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM02 | Can't wait for the family reunion this weekend | (blank) / (blank) / uncertain / (blank) / no | Excitement or dread. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM03 | Interesting choice of colour for the new building. | (blank) / (blank) / uncertain / (blank) / no | Polite criticism or a neutral remark. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM04 | Sure, let's do it your way. | (blank) / (blank) / uncertain / (blank) / no | Agreement or passive-aggressive. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM05 | That was certainly a meal. | (blank) / (blank) / uncertain / (blank) / no | Understatement or neutral. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM06 | My exam got postponed by a week. | (blank) / (blank) / no / inform / no | Postponement stated as a bare fact. | emotion | neutral **(change)** | final decision (reviewer) | E3 | high | The text contains no emotional expression (no emotion words, emphasis or emoji), so the neutral definition applies. Reviewer decision, revision 3. |
|  |  |  |  | sentiment | neutral **(change)** | final decision (reviewer) | E3 | high | Follows from a neutral emotion: the text expresses no positive or negative feeling. Reviewer decision, revision 3. |
|  |  |  |  | intent | inform | keep | I4 | high | A factual update. |
| AM07 | Fine. Whatever you think is best. | negative / (blank) / uncertain / (blank) / no | Passive-aggressive or sincere. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
|  |  |  |  | sentiment | (blank) **(change)** | insufficient context | S3 | medium | Negative only under the passive-aggressive reading; the sincere reading is neutral. |
| AM08 | Of course it's raining today. | negative / (blank) / uncertain / (blank) / no | Resigned irony ('Of course'). | sarcastic | uncertain | insufficient context | S2 | medium | Expecting bad luck is irony, not saying the opposite of what is meant. |
| AM09 | Guess I'm cooking dinner again tonight | (blank) / (blank) / uncertain / (blank) / no | Resignation or a neutral plan. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM10 | Wow, okay. | (blank) / (blank) / uncertain / (blank) / no | Two words. | sarcastic | uncertain | insufficient context | S3 | high | No basis for any label. |
| AM11 | The new update changed everything. | (blank) / (blank) / no / inform / no | A change of unknown direction ('changed everything'). | sentiment | (blank) | insufficient context | E3 | high | A strong reaction is implied but its direction is not stated, so neither neutral nor a polarity fits. |
| AM12 | Thanks for letting me know so early. | (blank) / (blank) / uncertain / (blank) / no | Genuine thanks or sarcasm about short notice. | sarcastic | uncertain | insufficient context | S3 | high | Both readings are plausible. |
| AM13 | Not bad for a Monday. | positive / (blank) / no / other / no | Mildly positive; intent is a catch-all. | sentiment | positive | keep | E1 | medium | 'Not bad' is mild approval. |
|  |  |  |  | intent | other | keep | I4 | medium | Sharing an everyday moment. |
| AM14 | I didn't expect the results to be like this. | (blank) / surprise / no / (blank) / no | Surprise of unknown direction. | emotion | surprise | keep | E1 | high | Explicitly unexpected. |
|  |  |  |  | sentiment | (blank) | insufficient context | E1 | high | Good or bad is not stated. |
| SN09 | I haven't eaten properly in days because of the stress | negative / sadness / no / vent / yes | Stress affecting eating. | emotion | sadness | keep | E2 | low | No specific future worry is named; fear is a reasonable alternative. |
|  |  |  |  | intent | vent | keep | I2 | medium | Centres on the writer's state; no request. |
|  |  |  |  | needs_support | yes | keep | N1 | high | Indicator present: impaired functioning (not eating for days). |
| GP03 | I love spending Sunday mornings with my grandma | positive / love / no / other / no | Sincere affection; contains 'love'. | emotion | love | keep | G1 | high | Warmth towards a person. |
|  |  |  |  | sarcastic | no | keep | S1 | high | Nothing in the post contradicts the affection. |
| GP12 | The sunset at the beach tonight was absolutely beautiful | positive / joy / no / other / no | Awe at a sunset. | emotion | joy | keep | G2 | high | Happiness about an experience. |
| GP13 | So grateful for my teammates, we pulled through together | positive / joy / no / celebrate / no | Appreciation of teammates after a shared success. | emotion | joy | keep | G2, G3 | medium | The emphasis is the shared success ('we pulled through together'), i.e. happiness about an outcome. Note: the training taxonomy maps gratitude to love. |
| GN07 | Someone keyed my car in the parking lot last night | negative / anger / no / complain / no | Property damage by an unknown person. | emotion | anger | keep | E2 | high | Resentment at someone's act. |
|  |  |  |  | intent | complain | keep | I1 | high | Dissatisfaction with an identifiable event. |
| GN14 | I'm disgusted by how they treated the waiter | negative / anger / no / complain / no | Moral disgust at others' behaviour. | intent | complain | keep | I1 | high | Criticises how others acted. |
| GN16 | The exam results are out tomorrow and I can't stop shaking | negative / fear / no / vent / no | Exam anxiety ('can't stop shaking'). | needs_support | no | keep | N3 | medium | An everyday stressor; the shaking is tied to tomorrow's results, not described as ongoing. |
| OS01 | I just love it when my phone dies at 2% | negative / anger / yes / complain / no | Phone battery dying early. | intent | complain | keep | I1 | medium | Dissatisfaction with an identifiable device behaviour. |
| OS04 | Yay, my flight got cancelled again, best day ever 🙃 | negative / anger / yes / complain / no | Repeated flight cancellation. | emotion | anger | keep | E2 | medium | Frustration at a repeated failure; sadness is defensible. |
|  |  |  |  | intent | complain | keep | I1 | high | Dissatisfaction with the cancellation. |
| OS05 | Nothing says relaxing weekend like doing my roommate's dishes | negative / anger / yes / complain / no | Doing a roommate's chores. | emotion | anger | keep | E2 | high | Resentment. |
|  |  |  |  | intent | complain | keep | I1 | high | Dissatisfaction with the roommate. |
| OS13 | My laptop decided to update during my presentation. Awesome. 🙂 | negative / anger / yes / complain / no | Laptop updated during a presentation. | intent | complain | keep | I1 | high | Dissatisfaction with a product's behaviour. |
| OS15 | Oh great, it's raining on the one day I forgot my umbrella ☔😃 | negative / anger / yes / complain / no | Rain on the day the umbrella was forgotten. | intent | complain | keep | I1 | low | Dissatisfaction with an identifiable situation; the writer's own forgetfulness makes vent a reasonable alternative. |
| OS16 | Can't wait to spend my entire holiday filling out tax forms! 🥳 | negative / anger / yes / complain / no | Tax forms over the holiday. | intent | complain | keep | I1 | medium | Dissatisfaction with an identifiable situation; joke is also defensible. |
| SS05 | Nice of the bus driver to wait for me. Oh wait, he didn't. | negative / anger / yes / complain / no | Bus driver did not wait. | intent | complain | keep | I1 | high | Dissatisfaction with the driver. |
| SS07 | Good to know my opinion matters so much in group projects | negative / anger / yes / complain / no | Feeling ignored in group projects. | intent | complain | keep | I1 | medium | Dissatisfaction with how the group treats the writer. |
| SN08 | My parents fight every night and I'm scared to go home | negative / fear / no / seek_help / yes | Fear about home; no request is made. | intent | vent **(change)** | definite correction | I2, I3 | medium | The post states the writer's fear but asks nothing; needs_support stays yes, so the support indicator is kept. |
| SN14 | I'm terrified about my test results from the hospital | negative / fear / no / vent / yes | Fear about hospital results. | needs_support | uncertain **(change)** | reasonable alternative | N2 | medium | Intense fear about a serious event, but no N1 indicator; treated like GN04 (surgery). |
|  |  |  |  | intent | vent | keep | I2 | high | No request is made. |
| GN06 | I miss my grandma every single day | negative / sadness / no / vent / no | Daily longing for a grandparent; edge case for N1. | needs_support | no | final decision (reviewer) | N1, N3 | high | An ongoing feeling (missing someone) without any indication of ongoing distress or impairment does not meet N1. Reviewer decision, revision 3. |
