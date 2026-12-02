"""Compare the merged Context/Intent call with the Phase 6 baseline (separate calls) on the same 110 posts.

    python eval/compare_merged_context_intent.py

Both runs are scored with the Phase 6 scorer (score_phase6.score_pipeline), so the numbers are computed the
same way. Writes eval/results/phase7/merged_context_intent/comparison.json and prints a side-by-side table.
All results are development-set results: T2 labels are human-reviewed, T3 labels are assistant drafts.
"""
import json
from pathlib import Path

from score_phase6 import score_pipeline

RES = Path(__file__).parent / "results"
BEFORE = RES / "pipeline_eval.json"
AFTER = RES / "phase7" / "merged_context_intent" / "pipeline_eval.json"
OUT = AFTER.with_name("comparison.json")
TIERS = ("human-reviewed", "assistant-drafted")


def pick(scores):
    perf = scores["performance"]
    row = {"latency_median_s": perf["latency_median_s"], "latency_mean_s": perf["latency_mean_s"],
           "latency_p95_s": perf["latency_p95_s"], "llm_calls_mean": perf["llm_calls_mean"],
           "llm_calls_distribution": perf["llm_calls_distribution"], "per_call_median_s": perf["per_call_median_s"],
           "json_ok": perf["json_ok"], "fallback_agents": perf["fallback_agents"],
           "revised_posts": scores["critic"].get("revised"), "critic": scores["critic"]}
    for tier in TIERS:
        t = scores[tier]
        row[tier] = {"final_equals_roberta": t["final_equals_roberta"], "emotion_final_accuracy": t["emotion_final"]["accuracy"],
                     "intent_accuracy": t["intent_accuracy"], "intent_n": t["intent_n"],
                     "sarcasm_context": t["sarcasm_context"], "support": t["support"]}
    return row


def changed_intents(before, after):
    old = {r["row"]["id"]: r["state"]["intent"]["intent"] for r in before["llm"]}
    new = {r["row"]["id"]: r["state"]["intent"]["intent"] for r in after["llm"]}
    diff = sorted(i for i in old if new.get(i) != old[i])
    return {"n": len(old), "changed": len(diff), "ids": diff}


def main():
    before, after = json.loads(BEFORE.read_text()), json.loads(AFTER.read_text())
    result = {"before_separate_calls": pick(score_pipeline(before)), "after_merged_call": pick(score_pipeline(after)),
              "intent_label_changes": changed_intents(before, after)}
    OUT.write_text(json.dumps(result, indent=1, default=str))
    b, a = result["before_separate_calls"], result["after_merged_call"]
    print(f"{'measure':<42}{'before':>14}{'after':>14}")
    for key in ("latency_median_s", "latency_mean_s", "latency_p95_s", "llm_calls_mean"):
        print(f"{key:<42}{b[key]:>14.2f}{a[key]:>14.2f}")
    print(f"{'json_ok':<42}{b['json_ok']:>14}{a['json_ok']:>14}")
    for tier in TIERS:
        for key in ("emotion_final_accuracy", "intent_accuracy"):
            print(f"{tier + ' ' + key:<42}{b[tier][key]:>14.3f}{a[tier][key]:>14.3f}")
        print(f"{tier + ' sarcasm F1 (Context)':<42}{b[tier]['sarcasm_context']['f1']:>14.3f}{a[tier]['sarcasm_context']['f1']:>14.3f}")
        print(f"{tier + ' support':<42}{str(b[tier]['support']):>14}  {a[tier]['support']}")
    print("intent labels changed:", result["intent_label_changes"]["changed"], "of", result["intent_label_changes"]["n"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
