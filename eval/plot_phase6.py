"""Charts for the Phase 6 report, from eval/results/phase6_scores.json and pipeline_eval.json.

    python eval/plot_phase6.py      -> eval/results/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

RES = Path(__file__).parent / "results"
FIG = RES / "figures"
EMOTIONS = ["anger", "fear", "joy", "love", "neutral", "sadness", "surprise"]
INK, MUTED, A, B = "#15213b", "#8d97b0", "#2563d9", "#d62828"


def confusion(ax, matrix, title):
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(7), EMOTIONS, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(7), EMOTIONS, fontsize=8)
    ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("annotated", fontsize=8); ax.set_title(title, fontsize=9, color=INK)
    peak = max(max(row) for row in matrix) or 1
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=7, color="white" if v > peak / 2 else INK)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    scores = json.loads((RES / "phase6_scores.json").read_text())
    pub = scores["public_T1"]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sources = ["isarcasm", "semeval2018_irony", "all"]
    for k, (name, key, colour) in enumerate((("RoBERTa (flag ≥ 0.90)", "roberta", A), ("Context Agent", "context", B))):
        f1 = [pub["sarcasm"][s]["roberta_0.90" if key == "roberta" else "context"]["f1"] for s in sources]
        ci = [pub["sarcasm"][s][f"{key}_f1_ci"] for s in sources]
        xs = [i + (k - 0.5) * 0.36 for i in range(3)]
        ax.bar(xs, f1, 0.34, color=colour, label=name)
        ax.errorbar(xs, f1, yerr=[[f - c[0] for f, c in zip(f1, ci)], [c[1] - f for f, c in zip(f1, ci)]], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.set_xticks(range(3), ["iSarcasmEval\n(sarcasm)", "SemEval-2018\n(irony)", "both"]); ax.set_ylim(0, 1); ax.set_ylabel("F1")
    ax.set_title("Public test sample (T1): sarcasm/irony F1, 95% bootstrap CI (n = 150 per source)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / "t1_sarcasm_f1.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    confusion(axes[0], pub["emotion"]["all"]["roberta"]["confusion"], f"RoBERTa (acc {pub['emotion']['all']['roberta']['accuracy']:.2f})")
    confusion(axes[1], pub["emotion"]["all"]["context_all"]["confusion"],
              f"Context Agent (acc {pub['emotion']['all']['context_all']['accuracy']:.2f}; null counted wrong)")
    fig.suptitle("Public test sample (T1): emotion, 280 posts, 40 per class", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "t1_emotion_confusion.png", dpi=160); plt.close(fig)

    pipe = scores["pipeline_T2_T3"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, tier, label in ((axes[0], "human-reviewed", "T2 human-reviewed (48 rows)"), (axes[1], "assistant-drafted", "T3 assistant-drafted (62 rows; not ground truth)")):
        m = pipe[tier]["emotion_final"]
        confusion(ax, m["confusion"], f"{label}\nacc {m['accuracy']:.2f}, n = {m['n']}")
    fig.suptitle("Eval set: final emotion (= RoBERTa) vs labels", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "t2_t3_emotion_confusion.png", dpi=160); plt.close(fig)

    runs = json.loads((RES / "pipeline_eval.json").read_text())["llm"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist([r["seconds"] for r in runs], bins=20, color=A)
    ax.set_xlabel("seconds per analysis (six agents, Gemma on)"); ax.set_ylabel("posts")
    ax.set_title(f"Pipeline latency, 110 posts (median {pipe['performance']['latency_median_s']:.1f} s, "
                 f"p95 {pipe['performance']['latency_p95_s']:.1f} s)", fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "pipeline_latency.png", dpi=160); plt.close(fig)
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
