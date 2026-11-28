"""Phase 6, tier T1: RoBERTa vs the Context Agent on seeded samples of the public test splits.

    python eval/run_public_eval.py --out eval/results/public_eval.json            # full run
    python eval/run_public_eval.py --out eval/results/public_dry.json --limit 5   # dry run

Labels here come from the original dataset annotators (never from the assistant):
  sarcasm  data/sarcasm_test.csv      iSarcasmEval (intended sarcasm, author-labelled) and SemEval-2018 Task 3
                                      (irony). Kept separate as `source`; never merged in reporting.
  emotion  data/natural_emotion_test.csv (GoEmotions) and data/tweet_emotion_test.csv (SemEval-2018 E-c).
           Only label-compatible rows are used (see EMOTION_RULES): no grouped or mapped emotions.

The Context Agent is called exactly as production calls it (same OllamaClient, CONTEXT_SYSTEM, post-only input
and ContextReading schema), but its raw proposed emotion is kept even when it equals RoBERTa's.
"""
import argparse, csv, hashlib, json, random, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "eval"))
warnings.filterwarnings("ignore")
from agents import prompts                       # noqa: E402
from agents.llm import OllamaClient              # noqa: E402
from agents.schemas import ContextReading        # noqa: E402
from model import Predictor                      # noqa: E402
from run_context_experiment import environment   # noqa: E402

SEED = 42
EMOTIONS = ["anger", "fear", "joy", "love", "neutral", "sadness", "surprise"]
SARCASM_PER_STRATUM = 75
EMOTION_PER_CLASS = 40
TWEET_SHARE = 20
EMOTION_RULES = {
    "goemotions": "single-label rows whose original GoEmotions label is itself one of the seven names "
                  "(excludes grouped labels such as admiration, gratitude, annoyance, disappointment)",
    "tweets": "rows whose single emotion is not derived from 'disgust' (disgust was mapped to anger); co-labels "
              "optimism/pessimism/anticipation/trust are allowed because they are not among the seven emotions",
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def read(name):
    rows = list(csv.DictReader(open(ROOT / "data" / f"{name}.csv", encoding="utf-8")))
    for i, r in enumerate(rows):
        r["row_index"] = i
    return rows


def sample():
    rng = random.Random(SEED)
    picks = []
    sarcasm = read("sarcasm_test")
    for source in ("isarcasm", "semeval2018_irony"):
        for label in ("1", "0"):
            pool = [r for r in sarcasm if r["source"] == source and r["sarcastic"] == label]
            for r in rng.sample(pool, SARCASM_PER_STRATUM):
                picks.append({"task": "sarcasm", "dataset": "sarcasm_test", "source": source, "row_index": r["row_index"],
                              "text": r["text"], "gold": label == "1"})
    goemo = [r for r in read("natural_emotion_test") if r["source_label"] == r["emotion"]]
    tweets = [r for r in read("tweet_emotion_test") if "disgust" not in r["source_labels"].split("+")]
    for emotion in EMOTIONS:
        tw_pool = [r for r in tweets if r["emotion"] == emotion]
        n_tw = min(TWEET_SHARE, len(tw_pool))
        for dataset, pool, n in (("tweet_emotion_test", tw_pool, n_tw),
                                 ("natural_emotion_test", [r for r in goemo if r["emotion"] == emotion], EMOTION_PER_CLASS - n_tw)):
            for r in rng.sample(pool, n):
                picks.append({"task": "emotion", "dataset": dataset,
                              "source": "tweets" if dataset.startswith("tweet") else "goemotions",
                              "row_index": r["row_index"], "text": r["text"], "gold": emotion,
                              "original_label": r.get("source_label", r.get("source_labels"))})
    return picks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="dry run: only the first N sampled posts of each task")
    args = parser.parse_args()
    picks = sample()
    if args.limit:
        picks = [p for t in ("sarcasm", "emotion") for p in [x for x in picks if x["task"] == t][:args.limit]]
    predictor, client = Predictor(), OllamaClient()
    if not client.is_available():
        sys.exit(f"Ollama is not usable: {client.reason}")
    env = environment(client)
    env["seed"] = SEED
    env["data_md5"] = {n: md5(ROOT / "data" / f"{n}.csv") for n in ("sarcasm_test", "natural_emotion_test", "tweet_emotion_test")}
    env["emotion_rules"] = EMOTION_RULES
    results = []
    for i, p in enumerate(picks, 1):
        roberta = predictor.predict(p["text"])
        t = time.perf_counter()
        reading = client.ask_json(prompts.CONTEXT_SYSTEM, prompts.context_prompt({"text": p["text"]}), ContextReading)
        seconds = time.perf_counter() - t
        results.append({**p,
                        "roberta": {"emotion": roberta["emotion"], "sarcasm_p": float(roberta["sarcasm_probability"]),
                                    "flagged": bool(roberta["sarcasm_flagged"]), "text_confidence": float(roberta["text_confidence"])},
                        "context": {"ok": reading is not None, "seconds": seconds,
                                    "is_sarcastic": reading.is_sarcastic if reading else None,
                                    "emotion": reading.proposed_emotion if reading else None,
                                    "cues": reading.cues if reading else [], "error": None if reading else client.last_error}})
        if i % 25 == 0 or args.limit:
            print(f"{i}/{len(picks)} {p['task']:7} {p['source']:18} gold={p['gold']!s:8} RoBERTa={roberta['emotion'] if p['task'] == 'emotion' else roberta['sarcasm_flagged']!s:8} "
                  f"Context={(reading.proposed_emotion if p['task'] == 'emotion' else reading.is_sarcastic) if reading else 'FAILED'!s} ({seconds:.1f}s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"environment": env, "counts": {t: sum(r["task"] == t for r in results) for t in ("sarcasm", "emotion")},
                                    "results": results}, ensure_ascii=False, indent=1, default=str))
    print(f"wrote {args.out} ({len(results)} posts)")


if __name__ == "__main__":
    main()
