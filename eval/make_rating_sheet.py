"""Build eval/response_rating_sheet.csv (30 responses for human rating) from eval/results/pipeline_eval.json.

    python eval/make_rating_sheet.py

Selection (seed 42): 4 posts from each of the 7 categories, plus 2 revised posts not already chosen, so the
Critic's output is rated too. Shown to the rater: the post, the system's reading (RoBERTa emotion/sentiment and
the Context Agent's interpretation), the final explanation and the suggested reply. Not shown: which agent or
model produced what, tiers, or any scores. Rating columns are left empty; see eval/RATING_RUBRIC.md.
"""
import csv, json, random
from pathlib import Path

HERE = Path(__file__).parent
SEED, PER_CATEGORY, EXTRA_REVISED = 42, 4, 2


def main():
    runs = json.loads((HERE / "results" / "pipeline_eval.json").read_text())["llm"]
    rng = random.Random(SEED)
    chosen = []
    for category in sorted({r["row"]["category"] for r in runs}):
        pool = [r for r in runs if r["row"]["category"] == category]
        chosen += rng.sample(pool, min(PER_CATEGORY, len(pool)))
    revised = [r for r in runs if r["state"]["revision_count"] and r not in chosen]
    chosen += rng.sample(revised, min(EXTRA_REVISED, len(revised)))
    rng.shuffle(chosen)
    with open(HERE / "response_rating_sheet.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "post", "system_emotion", "system_sentiment", "context_reading", "explanation",
                         "suggested_reply", "empathy_1to3", "relevance_1to3", "consistency_1to3", "faithfulness_1to3", "comment"])
        for i, r in enumerate(chosen, 1):
            s = r["state"]
            reading = f"{'sarcastic' if s['context']['is_sarcastic'] else 'literal'}: {s['context']['implied_meaning']}"
            writer.writerow([i, r["row"]["text"], s["final"]["emotion"], s["final"]["sentiment"], reading,
                             s["response"]["explanation"], s["response"]["suggested_reply"], "", "", "", "", ""])
    key = [{"item": i, "id": r["row"]["id"], "category": r["row"]["category"], "tier": r["tier"],
            "revised": bool(r["state"]["revision_count"]), "response_source": r["state"]["response"]["source"]}
           for i, r in enumerate(chosen, 1)]
    (HERE / "results" / "rating_key.json").write_text(json.dumps(key, indent=1))
    print(f"wrote response_rating_sheet.csv ({len(chosen)} items) and results/rating_key.json")


if __name__ == "__main__":
    main()
