"""Compare the submitted model (v1.1) with the v1.2 hard-negative experiment.

Evaluated on: the 20 benchmark questions (now a development set), the 54
held-out phrasings and 10 NEW check questions written before v1.2 was tested.
Run (after training both):  python experiments/compare_v1_1_v1_2.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chatbot import FAQBot  # noqa: E402


def score(bot, items):
    res = [(qid, q, bot.respond(q), acc) for qid, q, acc in items]
    return sum(r.intent in acc.split("|") for _, _, r, acc in res), res


def load():
    bench = [(r["id"], r["question"], r["acceptable"])
             for r in csv.DictReader(open(ROOT / "benchmark/benchmark_questions.csv", encoding="utf-8"))]
    held = [(f"H{i}", r["text"], "FALLBACK" if r["intent"] == "out_of_scope" else r["intent"])
            for i, r in enumerate(csv.DictReader(open(ROOT / "data/test_phrasings.csv", encoding="utf-8")))]
    new = [(r["id"], r["question"], r["acceptable"])
           for r in csv.DictReader(open(ROOT / "experiments/new_check_questions.csv", encoding="utf-8"))]
    return {"benchmark (20)": bench, "held-out (54)": held, "new check (10)": new}


def main():
    sets = load()
    bots = {"v1.1 submitted": FAQBot(ROOT / "models/nb_model.joblib"),
            "v1.2 hard negatives": FAQBot(ROOT / "models/experimental_v1_2.joblib")}
    lines = ["set," + ",".join(bots)]
    details = {}
    for sname, items in sets.items():
        row = [sname]
        for bname, bot in bots.items():
            s, res = score(bot, items)
            row.append(f"{s}/{len(items)}")
            details[(sname, bname)] = res
        lines.append(",".join(row))
    print("\n".join(lines))
    (ROOT / "experiments" / "comparison.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for sname in ("benchmark (20)", "new check (10)"):
        print(f"\n{sname}")
        for (a, b) in zip(details[(sname, "v1.1 submitted")], details[(sname, "v1.2 hard negatives")]):
            mark = "" if a[2].intent == b[2].intent else "   <-- changed"
            print(f"  {a[0]:4s} v1.1={a[2].intent:17s} v1.2={b[2].intent:17s} ok={a[2].intent in a[3].split('|'):d}/{b[2].intent in b[3].split('|'):d} {a[1]}{mark}")


if __name__ == "__main__":
    main()
