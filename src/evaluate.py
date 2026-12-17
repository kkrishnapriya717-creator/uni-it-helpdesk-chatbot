"""Evaluate the trained model on held-out phrasings (never used for training).

Outputs (in reports/):
  heldout_results.csv         per-question predictions
  evaluation_summary.json     accuracies, ablation, per-intent report
  confusion_matrix.png        intent confusion matrix on clean held-out data

Run:  python src/evaluate.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chatbot import FAQBot  # noqa: E402
from preprocess import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def add_typos(text: str, rng: random.Random, rate: float = 0.35) -> str:
    """Insert realistic keyboard errors into ~rate of the words longer than 3 letters."""
    out = []
    for w in text.split():
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["drop", "swap", "double", "sub"])
            if op == "drop":
                w = w[:i] + w[i + 1:]
            elif op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "double":
                w = w[:i] + w[i] + w[i:]
            else:
                w = w[:i] + rng.choice("aeiou") + w[i + 1:]
        out.append(w)
    return " ".join(out)


def gold_decision(intent: str) -> str:
    return "FALLBACK" if intent == "out_of_scope" else intent


def run(bot: FAQBot, rows, use_corrector=True):
    preds = []
    for text, _ in rows:
        if use_corrector:
            r = bot.respond(text)
        else:  # ablation: bypass the spelling corrector (normalisation only)
            saved = bot.corrector.correct
            bot.corrector.correct = normalize
            try:
                r = bot.respond(text)
            finally:
                bot.corrector.correct = saved
        preds.append(r)
    dec_acc = np.mean([p.intent == gold_decision(g) for p, (_, g) in zip(preds, rows)])
    top_acc = np.mean([p.top_intent == g for p, (_, g) in zip(preds, rows)])
    return preds, float(dec_acc), float(top_acc)


def main():
    bot = FAQBot()
    with open(ROOT / "data" / "test_phrasings.csv", encoding="utf-8") as f:
        rows = [(r["text"], r["intent"]) for r in csv.DictReader(f)]
    rng = random.Random(7)
    noisy_rows = [(add_typos(t, rng), y) for t, y in rows]

    results = {}
    clean_preds, results["clean_decision_acc"], results["clean_top1_acc"] = run(bot, rows)
    noisy_preds, results["noisy_decision_acc"], results["noisy_top1_acc"] = run(bot, noisy_rows)
    _, results["noisy_decision_acc_no_corrector"], results["noisy_top1_acc_no_corrector"] = \
        run(bot, noisy_rows, use_corrector=False)
    _, results["clean_decision_acc_no_corrector"], _ = run(bot, rows, use_corrector=False)
    results["n_heldout"] = len(rows)
    results["threshold"] = bot.threshold

    REPORTS.mkdir(exist_ok=True)
    with open(REPORTS / "heldout_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "text", "gold_intent", "decision", "top_intent", "confidence",
                    "corrected_text", "correct"])
        for name, rs, ps in (("clean", rows, clean_preds), ("noisy", noisy_rows, noisy_preds)):
            for (t, g), p in zip(rs, ps):
                w.writerow([name, t, g, p.intent, p.top_intent, f"{p.confidence:.3f}",
                            p.corrected, int(p.intent == gold_decision(g))])

    from sklearn.metrics import classification_report, confusion_matrix
    gold = [g for _, g in rows]
    top = [p.top_intent for p in clean_preds]
    labels = sorted(set(gold) | set(top))
    results["per_intent"] = classification_report(gold, top, labels=labels, output_dict=True,
                                                  zero_division=0)
    results["errors_clean"] = [
        {"text": t, "gold": g, "decision": p.intent, "conf": round(p.confidence, 3)}
        for (t, g), p in zip(rows, clean_preds) if p.intent != gold_decision(g)]
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = confusion_matrix(gold, top, labels=labels)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        ax.set_xlabel("Predicted intent (top-1)")
        ax.set_ylabel("True intent")
        ax.set_title("Held-out phrasings - confusion matrix")
        fig.tight_layout()
        fig.savefig(REPORTS / "confusion_matrix.png", dpi=150)
    except ImportError:
        print("matplotlib not installed - skipping confusion matrix plot")

    print(f"Held-out phrasings: {len(rows)}  (threshold {bot.threshold})")
    print(f"  clean : decision acc {results['clean_decision_acc']:.3f} | top-1 intent acc {results['clean_top1_acc']:.3f}")
    print(f"  noisy : decision acc {results['noisy_decision_acc']:.3f} | top-1 intent acc {results['noisy_top1_acc']:.3f}")
    print(f"  noisy, spell corrector OFF: decision acc {results['noisy_decision_acc_no_corrector']:.3f}")
    print(f"  clean, spell corrector OFF: decision acc {results['clean_decision_acc_no_corrector']:.3f}")
    print("Errors on clean held-out:")
    for e in results["errors_clean"]:
        print("  ", e)


if __name__ == "__main__":
    main()
