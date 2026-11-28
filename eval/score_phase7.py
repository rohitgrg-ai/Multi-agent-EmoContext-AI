"""Phase 7 / P5a: negation-aware Response-Context consistency check for evaluation (not production code).

    python eval/score_phase7.py      -> eval/results/phase7/p5a/baseline_rescored.json

Phase 6 flagged an explanation as inconsistent with the Context Agent when it mentioned sarcasm while the Context
reading was literal (or called a sarcastic post genuine). Its negation handling only knew "no sign/indication of
sarcasm" and "not sarcastic", so "no signs of sarcasm" or "no emojis or obvious signs of sarcasm" were counted as
claims of sarcasm. This module changes only that: a sarcasm or literal word is ignored as a claim when a negator
appears shortly before it in the same sentence. Everything else (the word lists, the decision rule, which posts are
checked) is the Phase 6 definition, imported unchanged from eval/score_phase6.py.

Not changed on purpose (needs a methodology decision): a bare mention of the classifier's score ("the sarcasm
probability is 52%") still counts as mentioning sarcasm, exactly as in Phase 6.

eval/score_phase6.py and eval/results/phase6_scores.json are not modified. The rescored output is a development-set
result (the 110-post eval set), with T2 and T3 reported separately.
"""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from score_phase6 import LITERAL_WORDS, SARCASM_WORDS   # noqa: E402

RES = ROOT / "eval" / "results"
OUT = RES / "phase7" / "p5a" / "baseline_rescored.json"
NEGATION_WINDOW = 6
NEGATORS = re.compile(r"\b(?:no|not|never|without|nor|lacks?|lacking|absence|isn't|wasn't|aren't|doesn't|don't|didn't|hardly)\b", re.I)
NOT_A_NEGATION = re.compile(r"\b(?:no doubt|not only|without doubt|no question)\b", re.I)
SENTENCE_BREAK = re.compile(r"[.!?;:]\s")


def _clause_before(text: str, start: int) -> str:
    """Text from the start of the current sentence up to `start`, limited to NEGATION_WINDOW words."""
    head = text[:start]
    breaks = list(SENTENCE_BREAK.finditer(head))
    clause = head[breaks[-1].end():] if breaks else head
    return " ".join(clause.split()[-NEGATION_WINDOW:])


def _negated(text: str, start: int) -> bool:
    window = _clause_before(text, start)
    return bool(NEGATORS.search(window)) and not NOT_A_NEGATION.search(window)


def claims(explanation: str) -> dict:
    """What the explanation asserts about sarcasm, with negation taken into account."""
    sarcasm = [(m.start(), _negated(explanation, m.start())) for m in SARCASM_WORDS.finditer(explanation)]
    literal = [(m.start(), _negated(explanation, m.start())) for m in LITERAL_WORDS.finditer(explanation)]
    says_sarcastic = any(not neg for _, neg in sarcasm)
    says_literal = any(not neg for _, neg in literal) or any(neg for _, neg in sarcasm)
    return {"says_sarcastic": says_sarcastic, "says_literal": says_literal}


def inconsistent(explanation: str, context_sarcastic: bool) -> bool:
    """Phase 6 decision rule, applied to negation-aware claims."""
    c = claims(explanation)
    if context_sarcastic:
        return c["says_literal"] and not c["says_sarcastic"]
    return c["says_sarcastic"]


def legacy_inconsistent(explanation: str, context_sarcastic: bool) -> bool:
    """The Phase 6 rule exactly as written in eval/score_phase6.py (kept to show what changed)."""
    says = bool(SARCASM_WORDS.search(explanation)) and not re.search(r"no (?:indication|sign) of sarcasm|not sarcastic", explanation, re.I)
    return (context_sarcastic and not says and bool(LITERAL_WORDS.search(explanation))) or (not context_sarcastic and says)


def rescore(runs):
    tiers = ("human-reviewed", "assistant-drafted")
    out = {}
    for version, pick in (("final", lambda s: s["response"]), ("first_draft", lambda s: s["response_history"][0])):
        rows = []
        for r in runs:
            s = r["state"]
            if s["context"]["source"] != "llm":
                continue
            expl, ctx = pick(s)["explanation"], s["context"]["is_sarcastic"]
            rows.append({"id": r["row"]["id"], "tier": r["tier"], "context_sarcastic": ctx,
                         "phase6_rule": legacy_inconsistent(expl, ctx), "p5a_rule": inconsistent(expl, ctx),
                         "explanation": expl})
        out[version] = {
            "checked": len(rows),
            "by_tier": {t: {"checked": sum(x["tier"] == t for x in rows),
                            "phase6_rule_flags": sorted(x["id"] for x in rows if x["tier"] == t and x["phase6_rule"]),
                            "p5a_rule_flags": sorted(x["id"] for x in rows if x["tier"] == t and x["p5a_rule"])} for t in tiers},
            "changed": [{k: x[k] for k in ("id", "tier", "context_sarcastic", "phase6_rule", "p5a_rule", "explanation")}
                        for x in rows if x["phase6_rule"] != x["p5a_rule"]],
        }
    return out


def main():
    runs = json.loads((RES / "pipeline_eval.json").read_text())["llm"]
    saved = {x["id"] for x in json.loads((RES / "phase6_scores.json").read_text())["pipeline_T2_T3"]["response_auto"]["explanation_context_inconsistent"]}
    result = rescore(runs)
    reproduced = {i for t in result["final"]["by_tier"].values() for i in t["phase6_rule_flags"]}
    assert reproduced == saved, f"legacy rule does not reproduce Phase 6 flags: {reproduced ^ saved}"
    report = {"description": "Phase 6 pipeline outputs (eval/results/pipeline_eval.json) rescored with the P5a negation-aware "
                             "Response-Context consistency rule. DEVELOPMENT-SET result (110-post eval set); T2 and T3 "
                             "kept separate. Phase 6 files are unchanged.",
              "phase6_flags_reproduced_exactly": True, "negation_window_words": NEGATION_WINDOW, **result}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for version in ("final", "first_draft"):
        print(version, {t: (len(v["phase6_rule_flags"]), len(v["p5a_rule_flags"])) for t, v in result[version]["by_tier"].items()},
              "changed:", [c["id"] for c in result[version]["changed"]])
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
