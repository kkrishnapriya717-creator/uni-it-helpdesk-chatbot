"""Check that no held-out or benchmark question is (nearly) a training phrasing.

Reports, for every test question, the most similar training phrasing by
token Jaccard similarity after normalisation. Fails if any pair is >= 0.8.
Run:  python src/check_leakage.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 0.8


def jaccard(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1, len(a | b))


def main():
    kb = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))
    train = [(normalize(p), p) for it in kb["intents"] for p in it["patterns"]]
    tests = []
    with open(ROOT / "data" / "test_phrasings.csv", encoding="utf-8") as f:
        tests += [("held-out", r["text"]) for r in csv.DictReader(f)]
    with open(ROOT / "benchmark" / "benchmark_questions.csv", encoding="utf-8") as f:
        tests += [(f"benchmark {r['id']}", r["question"]) for r in csv.DictReader(f)]
    worst = 0.0
    bad = []
    for src, q in tests:
        nq = normalize(q)
        sim, closest = max((jaccard(nq, nt), raw) for nt, raw in train)
        worst = max(worst, sim)
        if sim >= LIMIT:
            bad.append((src, q, closest, sim))
        if src.startswith("benchmark"):
            print(f"{src:13s} max-sim {sim:.2f}  '{q}'  ~  '{closest}'")
    print(f"\nChecked {len(tests)} test questions against {len(train)} training phrasings; "
          f"highest similarity {worst:.2f}")
    if bad:
        print("LEAKAGE:", *bad, sep="\n  ")
        sys.exit(1)
    print("OK - no test question is a (near-)duplicate of a training phrasing.")


if __name__ == "__main__":
    main()
