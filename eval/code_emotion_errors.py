"""Assistant-coded error analysis of the Context Agent on public love/surprise/fear posts (Phase 6).

    python eval/code_emotion_errors.py   -> eval/results/emotion_error_coding.csv + printed tallies

THIS CODING IS THE ASSISTANT'S JUDGEMENT FROM THE TEXT, NOT HUMAN GROUND TRUTH. The public labels are not changed.
Codes (fixed before tallying):
  C    Context matches the public label.
  TM   taxonomy mismatch (love only): the post expresses liking/enjoying a thing, activity, place or content,
       which the dataset labels love but this project's guideline G2 calls joy, and Context answered joy.
  MIX  the text clearly expresses the gold emotion and another emotion; Context chose the other one.
  AD   annotation disagreement: the text alone does not clearly support the gold label (idioms, others'
       emotions described, quotes, incoherent text, sarcastic use of the emotion word).
  ME   genuine model error: the text clearly expresses the gold emotion and Context's label is wrong.
Love posts also get a subtype: affection (towards a person, animal, group or God), enjoyment (things/activities),
or unsupported (the AD cases).
Order of items = order in eval/results/public_eval.json for each gold class (L00..L39, S00..S39, F00..F39).
"""
import csv, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CODES = {
    "love": "ME AD AD AD AD AD AD C AD AD TM TM TM AD AD ME TM AD ME TM AD TM AD TM AD TM TM ME AD C AD AD TM C TM TM TM ME AD AD",
    "surprise": "AD AD C ME ME ME AD AD AD AD AD ME AD ME C ME AD C ME MIX AD ME AD ME ME MIX AD ME C AD AD AD AD AD AD C ME AD C MIX",
    "fear": "C C AD ME AD ME AD AD AD C C ME AD C C AD ME AD ME ME ME MIX AD C C AD AD AD AD AD AD C C C MIX AD AD C AD AD",
}
AFFECTION = {0, 7, 15, 18, 29, 33, 37}
ENJOYMENT = {10, 11, 12, 16, 19, 21, 23, 25, 26, 27, 32, 34, 35, 36}
CATEGORY = {"C": "correct", "TM": "1 potential taxonomy mismatch", "AD": "2 annotation disagreement or ambiguity",
            "MIX": "2 annotation disagreement or ambiguity", "ME": "3 genuine model error under project guidelines"}
RULES = {"C": "C: Context equals public label",
         "TM": "TM: love label on liking/enjoyment of a thing; G2 says joy; Context=joy",
         "AD": "AD: gold label not clearly supported by the text alone",
         "MIX": "MIX: gold emotion and another emotion both explicit; single label cannot hold both",
         "ME": "ME: gold emotion clearly expressed; Context label wrong"}
NOTES = {
    "L00": "divine love (affection); Context joy", "L09": "love as a slogan, not felt affection", "L13": "loss/grief; sadness reasonable",
    "L17": "'would love to have a word' is an idiom", "L24": "ironic 'I love how'", "L27": "liking a trend; Context said neutral, not joy",
    "L31": "describes others' liking; writer is arguing", "L34": "'I'd love to see' = wish for a thing",
    "S01": "no explicit surprise marker", "S18": "disbelief 'no clue how'", "S21": "expectation violated ('I thought')",
    "S26": "'looks unreal' borderline; coded AD", "S32": "sarcastic 'SHOCKED'", "S19": "surprise + joy both explicit",
    "S25": "'What?!' + anger", "S39": "'Can't believe' + joy",
    "F02": "'nightmare' as metaphor", "F04": "'God fearing' is not fear", "F16": "'still trembling' implies fear",
    "F18": "shaking for 30 minutes implies fear", "F21": "'scary' + 'I hate that'", "F29": "'I'm afraid' idiom (= regret)",
    "F34": "'scared' + 'it hurts'", "F38": "'creepy' fits disgust/anger as well",
}


def main():
    rows = [r for r in json.loads((HERE / "results" / "public_eval.json").read_text())["results"] if r["task"] == "emotion"]
    out, summary = [], {}
    for gold, codes in CODES.items():
        items, codes = [r for r in rows if r["gold"] == gold], codes.split()
        assert len(items) == len(codes) == 40, (gold, len(items), len(codes))
        for i, (r, code) in enumerate(zip(items, codes)):
            pid = f"{gold[0].upper()}{i:02d}"
            correct = r["context"]["emotion"] == gold
            assert (code == "C") == correct, f"{pid}: code {code} contradicts Context={r['context']['emotion']}"
            if code == "TM":
                assert r["context"]["emotion"] == "joy", pid
            subtype = ("affection" if i in AFFECTION else "enjoyment" if i in ENJOYMENT else "unsupported") if gold == "love" else ""
            answer = r["context"]["emotion"] or "null"
            default_reason = {
                "C": f"Context answered {gold}, matching the public label.",
                "TM": "Post expresses liking/enjoying a thing or activity; the dataset labels this love, guideline G2 calls it joy, and Context answered joy.",
                "MIX": f"Text clearly expresses both {gold} and {answer}; Context chose {answer}.",
                "AD": f"Text alone does not clearly express {gold}.",
                "ME": f"Text clearly expresses {gold}; Context answered {answer}.",
            }[code]
            out.append({"item": pid, "source": r["source"], "row_index": r["row_index"], "gold": gold,
                        "context": answer, "roberta": r["roberta"]["emotion"], "code": code,
                        "category": CATEGORY[code], "rule": RULES[code], "love_subtype": subtype,
                        "reason": f"{default_reason} {NOTES[pid]}." if pid in NOTES else default_reason,
                        "coding_basis": "assistant-coded from the text; not human ground truth", "text": r["text"]})
        mine = [o for o in out if o["gold"] == gold]
        summary[gold] = {"n": 40, "codes": dict(Counter(o["code"] for o in mine)),
                         "roberta_correct_by_code": {c: f"{sum(o['roberta'] == gold for o in mine if o['code'] == c)}/{sum(o['code'] == c for o in mine)}"
                                                     for c in ("C", "TM", "MIX", "AD", "ME") if any(o["code"] == c for o in mine)},
                         "context_answers_on_ME": dict(Counter(o["context"] for o in mine if o["code"] == "ME"))}
        if gold == "love":
            for sub in ("affection", "enjoyment", "unsupported"):
                s = [o for o in mine if o["love_subtype"] == sub]
                summary[gold][f"subtype_{sub}"] = {"n": len(s), "context_correct": sum(o["context"] == "love" for o in s),
                                                   "context_joy": sum(o["context"] == "joy" for o in s),
                                                   "roberta_correct": sum(o["roberta"] == "love" for o in s)}
    with open(HERE / "results" / "emotion_error_coding.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0])); writer.writeheader(); writer.writerows(out)
    (HERE / "results" / "emotion_error_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
