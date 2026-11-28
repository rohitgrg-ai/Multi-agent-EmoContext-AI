"""Phase 6 scorer. Reads eval/results/public_eval.json and eval/results/pipeline_eval.json and writes
eval/results/phase6_scores.json plus a printed summary. Tiers are never merged:

  T1  public test splits, labels from the original annotators (reported per source)
  T2  eval set, 48 human-reviewed rows (small, biased towards hard cases, no neutral category)
  T3  eval set, 62 assistant-drafted rows (NOT human ground truth)

Uncertainty: bootstrap 95% intervals (2,000 resamples, seed 42) and exact McNemar tests on paired outcomes.
"""
import json, random, re, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agents.faithfulness import check_explanation          # noqa: E402
from agents.schemas import EmotionResult, SentimentResult  # noqa: E402

RES = ROOT / "eval" / "results"
EMOTIONS = ["anger", "fear", "joy", "love", "neutral", "sadness", "surprise"]
BOOT, SEED = 2000, 42


def binary(gold, pred):
    tp = sum(g and p for g, p in zip(gold, pred)); tn = sum(not g and not p for g, p in zip(gold, pred))
    fp = sum(not g and p for g, p in zip(gold, pred)); fn = sum(g and not p for g, p in zip(gold, pred))
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(gold), "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "accuracy": (tp + tn) / len(gold) if gold else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def multiclass(gold, pred):
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=EMOTIONS, average="macro", zero_division=0)
    per = precision_recall_fscore_support(gold, pred, labels=EMOTIONS, average=None, zero_division=0)
    return {"n": len(gold), "accuracy": sum(g == q for g, q in zip(gold, pred)) / len(gold) if gold else 0.0,
            "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "per_class_f1": dict(zip(EMOTIONS, [float(x) for x in per[2]])),
            "confusion": confusion_matrix(gold, pred, labels=EMOTIONS).tolist()}


def bootstrap(items, stat, n=BOOT):
    if not items:
        return None
    rng, values = random.Random(SEED), []
    for _ in range(n):
        sample = [items[rng.randrange(len(items))] for _ in items]
        values.append(stat(sample))
    values.sort()
    return [values[int(0.025 * n)], values[int(0.975 * n)]]


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired correct/incorrect outcomes (a = baseline, b = comparison)."""
    b_only = sum(not a and b for a, b in zip(correct_a, correct_b)); a_only = sum(a and not b for a, b in zip(correct_a, correct_b))
    p = binomtest(b_only, b_only + a_only, 0.5).pvalue if b_only + a_only else 1.0
    return {"only_comparison_correct": b_only, "only_baseline_correct": a_only, "p_value": p}


def score_public(data):
    rows, out = data["results"], {"sarcasm": {}, "emotion": {}}
    for source in ("isarcasm", "semeval2018_irony", "all"):
        sub = [r for r in rows if r["task"] == "sarcasm" and (source == "all" or r["source"] == source)]
        if not sub:
            out["sarcasm"][source] = {"n": 0}
            continue
        ok = [r for r in sub if r["context"]["ok"]]
        gold = [r["gold"] for r in ok]
        rob90, rob50 = [r["roberta"]["flagged"] for r in ok], [r["roberta"]["sarcasm_p"] >= 0.5 for r in ok]
        ctx = [bool(r["context"]["is_sarcastic"]) for r in ok]
        f1 = lambda xs, k: binary([x[0] for x in xs], [x[k] for x in xs])["f1"]
        paired = list(zip(gold, rob90, ctx))
        out["sarcasm"][source] = {
            "n": len(sub), "context_failed": len(sub) - len(ok),
            "roberta_0.90": binary(gold, rob90), "roberta_0.50": binary(gold, rob50), "context": binary(gold, ctx),
            "context_f1_ci": bootstrap(paired, lambda s: f1(s, 2)), "roberta_f1_ci": bootstrap(paired, lambda s: f1(s, 1)),
            "f1_difference_ci": bootstrap(paired, lambda s: f1(s, 2) - f1(s, 1)),
            "mcnemar_context_vs_roberta": mcnemar([g == x for g, x in zip(gold, rob90)], [g == x for g, x in zip(gold, ctx)]),
        }
    for source in ("goemotions", "tweets", "all"):
        sub = [r for r in rows if r["task"] == "emotion" and (source == "all" or r["source"] == source)]
        if not sub:
            out["emotion"][source] = {"n": 0}
            continue
        gold = [r["gold"] for r in sub]
        rob = [r["roberta"]["emotion"] for r in sub]
        ctx = [r["context"]["emotion"] or "none" for r in sub]
        answered = [r for r in sub if r["context"]["emotion"]]
        uncertain = [r for r in sub if r["roberta"]["text_confidence"] < 0.5 or 0.5 <= r["roberta"]["sarcasm_p"] < 0.9]
        out["emotion"][source] = {
            "n": len(sub), "roberta": multiclass(gold, rob), "context_all": multiclass(gold, ctx),
            "context_coverage": len(answered) / len(sub) if sub else 0.0,
            "context_answered_only": multiclass([r["gold"] for r in answered], [r["context"]["emotion"] for r in answered]),
            "mcnemar_context_vs_roberta": mcnemar([g == x for g, x in zip(gold, rob)], [g == x for g, x in zip(gold, ctx)]),
            "accuracy_difference_ci": bootstrap(list(zip(gold, rob, ctx)), lambda s: sum(g == c for g, _, c in s) / len(s) - sum(g == o for g, o, _ in s) / len(s)),
            "counterfactual_roberta_uncertain": {
                "n": len(uncertain),
                "roberta_accuracy": sum(r["roberta"]["emotion"] == r["gold"] for r in uncertain) / len(uncertain) if uncertain else None,
                "context_accuracy": sum(r["context"]["emotion"] == r["gold"] for r in uncertain) / len(uncertain) if uncertain else None},
            "agreement": {"n_agree": sum(r["context"]["emotion"] == r["roberta"]["emotion"] for r in sub),
                          "accuracy_when_agree": (lambda a: sum(r["gold"] == r["roberta"]["emotion"] for r in a) / len(a) if a else None)(
                              [r for r in sub if r["context"]["emotion"] == r["roberta"]["emotion"]])},
        }
    out["latency"] = {"context_median_s": statistics.median(r["context"]["seconds"] for r in rows),
                      "context_mean_s": statistics.mean(r["context"]["seconds"] for r in rows),
                      "json_ok": f"{sum(r['context']['ok'] for r in rows)}/{len(rows)}"}
    return out


SARCASM_WORDS = re.compile(r"sarcas|ironic|irony", re.I)
LITERAL_WORDS = re.compile(r"no (?:indication|sign) of sarcasm|not sarcastic|genuine(?:ly)?|sincere(?:ly)?|literal", re.I)


def score_pipeline(data):
    runs, out = data["llm"], {}
    for tier in ("human-reviewed", "assistant-drafted"):
        sub = [r for r in runs if r["tier"] == tier]
        st = lambda r: r["state"]
        emo = [(r["row"]["expected_emotion"], st(r)["final"]["emotion"], st(r)["emotion"].get("baseline_label"))
               for r in sub if r["row"]["expected_emotion"]]
        sent = [(r["row"]["expected_sentiment"], st(r)["final"]["sentiment"], st(r)["sentiment"].get("baseline_label"))
                for r in sub if r["row"]["expected_sentiment"]]
        sar = [(r["row"]["sarcastic"] == "yes", st(r)["emotion"]["sarcasm_flagged"], st(r)["context"]["is_sarcastic"])
               for r in sub if r["row"]["sarcastic"] in ("yes", "no")]
        intent = [(r["row"]["intent"], st(r)["intent"]["intent"]) for r in sub if r["row"]["intent"]]
        support = [(r["row"]["needs_support"] == "yes", st(r)["intent"]["needs_support"]) for r in sub if r["row"]["needs_support"] in ("yes", "no")]
        out[tier] = {
            "rows": len(sub), "categories": dict(Counter(r["row"]["category"] for r in sub)),
            "final_equals_roberta": f"{sum(st(r)['final']['emotion'] == st(r)['emotion']['label'] for r in sub)}/{len(sub)}",
            "emotion_final": multiclass([g for g, _, _ in emo], [p for _, p, _ in emo]) if emo else None,
            "emotion_tfidf_non_neutral": (lambda b: multiclass([g for g, _ in b], [p for _, p in b]) if b else None)(
                [(g, b) for g, _, b in emo if g != "neutral" and b]),
            "sentiment_final_accuracy": sum(g == p for g, p, _ in sent) / len(sent) if sent else None,
            "sentiment_tfidf_accuracy": sum(g == b for g, _, b in sent) / len(sent) if sent else None, "sentiment_n": len(sent),
            "sarcasm_roberta": binary([g for g, _, _ in sar], [r for _, r, _ in sar]) if sar else None,
            "sarcasm_context": binary([g for g, _, _ in sar], [c for _, _, c in sar]) if sar else None,
            "sarcasm_mcnemar": mcnemar([g == r for g, r, _ in sar], [g == c for g, _, c in sar]) if sar else None,
            "intent_accuracy": sum(g == p for g, p in intent) / len(intent) if intent else None, "intent_n": len(intent),
            "intent_confusions": Counter(f"{g}->{p}" for g, p in intent if g != p).most_common(6),
            "support": binary([g for g, _ in support], [p for _, p in support]) if support else None,
        }
    revised = [r for r in runs if r["state"]["revision_count"]]
    fixed, introduced, unchanged, details = Counter(), Counter(), Counter(), []
    for r in revised:
        c1, c2 = r["state"]["critic_history"][0], r["state"]["critic_history"][-1]
        f1 = {k for k, v in c1["rule_checks"].items() if not v}; f2 = {k for k, v in c2["rule_checks"].items() if not v}
        for k in f1 - f2: fixed[k] += 1
        for k in f2 - f1: introduced[k] += 1
        for k in f1 & f2: unchanged[k] += 1
        details.append({"id": r["row"]["id"], "trigger": "rules" if f1 else ("LLM review" if c1["llm_reviewed"] else "unknown"),
                        "pass1_failed": sorted(f1), "pass2_failed": sorted(f2), "pass1_issues": c1["issues"],
                        "final_approved": c2["approved"]})
    out["critic"] = {"posts": len(runs), "revised": len(revised), "revision_rate": len(revised) / len(runs),
                     "triggered_by": dict(Counter(d["trigger"] for d in details)),
                     "checks_fixed": dict(fixed), "checks_introduced": dict(introduced), "checks_unchanged": dict(unchanged),
                     "approved_after_revision": sum(d["final_approved"] for d in details), "details": details,
                     "llm_reviews": sum(c["schema"] == "CriticReview" for r in runs for c in r["calls"])}
    faith, inconsistent = [], []
    for r in runs:
        s = r["state"]
        problems = {k: v for k, v in check_explanation(r["row"]["text"], EmotionResult(**s["emotion"]), SentimentResult(**s["sentiment"]),
                                                       s["response"]["explanation"]).items() if v}
        if problems:
            faith.append({"id": r["row"]["id"], "problems": problems})
        expl, ctx = s["response"]["explanation"], s["context"]["is_sarcastic"]
        says_sarcastic = bool(SARCASM_WORDS.search(expl)) and not re.search(r"no (?:indication|sign) of sarcasm|not sarcastic", expl, re.I)
        if s["context"]["source"] == "llm" and ((ctx and not says_sarcastic and LITERAL_WORDS.search(expl)) or (not ctx and says_sarcastic)):
            inconsistent.append({"id": r["row"]["id"], "context_sarcastic": ctx, "explanation": expl[:220]})
    out["response_auto"] = {"faithfulness_flags_final": faith, "explanation_context_inconsistent": inconsistent,
                            "reply_chars_median": statistics.median(len(r["state"]["response"]["suggested_reply"]) for r in runs)}
    calls = [c for r in runs for c in r["calls"]]
    secs = sorted(r["seconds"] for r in runs)
    per = defaultdict(list)
    for c in calls:
        per[c["schema"]].append(c["seconds"])
    fb = sorted(f["seconds"] for f in data["fallback"])
    out["performance"] = {
        "analyses": len(runs), "latency_mean_s": statistics.mean(secs), "latency_median_s": statistics.median(secs),
        "latency_p95_s": secs[max(0, int(0.95 * len(secs)) - 1)], "latency_max_s": secs[-1],
        "per_call_median_s": {k: statistics.median(v) for k, v in per.items()},
        "llm_calls_mean": len(calls) / len(runs), "llm_calls_distribution": dict(sorted(Counter(len(r["calls"]) for r in runs).items())),
        "json_ok": f"{sum(c['ok'] for c in calls)}/{len(calls)}",
        "fallback_agents": {a: sum(r["state"][a]["source"] == "fallback" for r in runs) for a in ("context", "intent", "response")},
        "ollama_off_median_ms": statistics.median(fb) * 1000, "ollama_off_max_ms": fb[-1] * 1000,
        "ollama_off_final_equal": f"{sum(f['final_emotion'] == r['state']['final']['emotion'] for f, r in zip(data['fallback'], runs))}/{len(runs)}",
        "memory_start": data["memory_start"], "memory_end": data["memory_end"],
        "min_free_pct": min(r["memory"]["free_pct"] for r in runs), "max_swap_mb": max(r["memory"]["swap_used_mb"] for r in runs),
    }
    patterns = defaultdict(list)
    for r in runs:
        s, row = r["state"], r["row"]
        if row["expected_emotion"] and row["sarcastic"] == "yes" and s["emotion"]["label"] in ("love", "joy") and row["expected_emotion"] != s["emotion"]["label"]:
            patterns["RoBERTa reads sarcastic complaint as love/joy"].append((row["id"], r["tier"]))
        if row["sarcastic"] == "no" and s["emotion"]["sarcasm_flagged"]:
            patterns["RoBERTa false sarcasm flag on sincere post"].append((row["id"], r["tier"]))
        if row["sarcastic"] == "yes" and not s["emotion"]["sarcasm_flagged"]:
            patterns["RoBERTa misses sarcasm (< 0.90)"].append((row["id"], r["tier"]))
        if row["sarcastic"] in ("yes", "no") and s["context"]["is_sarcastic"] != (row["sarcastic"] == "yes"):
            patterns["Context sarcasm wrong"].append((row["id"], r["tier"]))
        alt = s["final"].get("alternative_emotion")
        if alt and row["expected_emotion"] and alt != row["expected_emotion"] and s["emotion"]["label"] == row["expected_emotion"]:
            patterns["Context alternative wrong where RoBERTa right"].append((row["id"], r["tier"]))
        if alt and row["expected_emotion"] and alt == row["expected_emotion"] and s["emotion"]["label"] != row["expected_emotion"]:
            patterns["Context alternative right where RoBERTa wrong"].append((row["id"], r["tier"]))
        if row["intent"] and {row["intent"], s["intent"]["intent"]} == {"complain", "vent"}:
            patterns["Intent complain/vent confusion"].append((row["id"], r["tier"]))
        if row["needs_support"] == "no" and s["intent"]["needs_support"]:
            patterns["Support flagged on non-support post"].append((row["id"], r["tier"]))
    out["error_patterns"] = {k: {"count": len(v), "by_tier": dict(Counter(t for _, t in v)), "ids": [i for i, _ in v]} for k, v in patterns.items()}
    return out


def main():
    scores = {"public_T1": score_public(json.loads((RES / "public_eval.json").read_text())),
              "pipeline_T2_T3": score_pipeline(json.loads((RES / "pipeline_eval.json").read_text()))}
    (RES / "phase6_scores.json").write_text(json.dumps(scores, indent=1, default=str))
    print(json.dumps(scores, indent=1, default=str)[:200], "...\nwrote", RES / "phase6_scores.json")


if __name__ == "__main__":
    main()
