"""Train the Multinomial Naive Bayes intent classifier.

Steps
1. Load training phrasings from data/faq.json (held-out and benchmark
   phrasings are NOT used here).
2. Fit the spelling corrector on the training vocabulary.
3. Grid-search the feature set and the NB smoothing parameter alpha with
   stratified 5-fold cross-validation (macro-F1).
4. Choose the confidence threshold for the "I don't know" fallback from
   out-of-fold probabilities.
5. Fit the final model on all training phrasings and save it to models/.

Run:  python src/train.py
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import STOPWORDS, SpellCorrector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "faq.json"
MODEL_DIR = ROOT / "models"
OOS = "out_of_scope"
SMALLTALK = {"greeting", "thanks", "goodbye"}
SEED = 42


def load_kb(path: Path = DATA):
    kb = json.loads(path.read_text(encoding="utf-8"))
    texts, labels = [], []
    for it in kb["intents"]:
        for p in it["patterns"]:
            texts.append(p)
            labels.append(it["tag"])
    return kb, texts, labels


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", CountVectorizer(analyzer="word", ngram_range=(1, 2),
                                 token_pattern=r"(?u)\b\w+\b")),
        ("char", CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ])
    return Pipeline([
        ("features", features),
        ("tfidf", TfidfTransformer()),
        ("nb", MultinomialNB()),
    ])


STOP_LIST = sorted(STOPWORDS)

PARAM_GRID = [
    {   # words only
        "features__char": ["drop"],
        "features__word__ngram_range": [(1, 1), (1, 2)],
        "features__word__stop_words": [None, STOP_LIST],
        "tfidf": ["passthrough", TfidfTransformer(sublinear_tf=True)],
        "nb__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0],
    },
    {   # words + character n-grams (robust to typos)
        "features__word__ngram_range": [(1, 1), (1, 2)],
        "features__word__stop_words": [None, STOP_LIST],
        "features__char__ngram_range": [(2, 4), (3, 5)],
        "tfidf": ["passthrough", TfidfTransformer(sublinear_tf=True)],
        "nb__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0],
    },
]


def pretty_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, list):
            v = "custom stop-word list" if v else "none"
        elif v is None:
            v = "none"
        elif not isinstance(v, (int, float, tuple, str)):
            v = str(v)
        out[k] = v if not isinstance(v, tuple) else str(v)
    return out


def decide(proba_row, classes, threshold):
    i = int(np.argmax(proba_row))
    label, p = classes[i], float(proba_row[i])
    if label == OOS or p < threshold:
        return "FALLBACK"
    return label


def choose_threshold(proba, classes, y_true):
    """Pick the threshold that maximises out-of-fold decision accuracy.

    Gold label for out-of-scope phrasings is FALLBACK. Among equally good
    thresholds the middle of the best plateau is taken (more robust).
    """
    gold = ["FALLBACK" if y == OOS else y for y in y_true]
    grid = np.round(np.arange(0.0, 0.91, 0.01), 2)
    accs = []
    for t in grid:
        pred = [decide(r, classes, t) for r in proba]
        accs.append(float(np.mean([p == g for p, g in zip(pred, gold)])))
    accs = np.array(accs)
    best = accs.max()
    plateau = grid[accs >= best - 1e-9]
    return float(np.round(np.median(plateau), 2)), float(best), list(zip(grid.tolist(), accs.tolist()))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", help="JSON file with additional phrasings (experiments)")
    ap.add_argument("--out", default=str(MODEL_DIR / "nb_model.joblib"))
    args = ap.parse_args()
    out_path = Path(args.out)

    kb, raw_texts, labels = load_kb()
    if args.extra:
        extra = json.loads(Path(args.extra).read_text(encoding="utf-8"))["add"]
        for tag, phr in extra.items():
            raw_texts += phr
            labels += [tag] * len(phr)
        kb["meta"]["version"] += "+" + Path(args.extra).stem
    corrector = SpellCorrector().fit(raw_texts)
    texts = [corrector.correct(t) for t in raw_texts]
    print(f"Training phrasings: {len(texts)} across {len(set(labels))} intents")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(build_pipeline(), PARAM_GRID, scoring="f1_macro",
                          cv=cv, n_jobs=-1, refit=True)
    search.fit(texts, labels)
    print(f"Best CV macro-F1: {search.best_score_:.3f}")
    print("Best params:", pretty_params(search.best_params_))

    best = search.best_estimator_
    oof_pred = cross_val_predict(best, texts, labels, cv=cv)
    oof_acc = float(np.mean(np.array(oof_pred) == np.array(labels)))
    oof_proba = cross_val_predict(best, texts, labels, cv=cv, method="predict_proba")
    classes = sorted(set(labels))  # cross_val_predict orders columns like this
    threshold, thr_acc, curve = choose_threshold(oof_proba, classes, labels)
    print(f"Out-of-fold intent accuracy: {oof_acc:.3f}")
    print(f"Fallback threshold: {threshold}  (OOF decision accuracy {thr_acc:.3f})")

    best.fit(texts, labels)  # final fit on all training phrasings

    domain_vocab = set()
    for t, y in zip(texts, labels):
        if y != OOS and y not in SMALLTALK:
            domain_vocab.update(t.split())
    smalltalk_vocab = set()
    for t, y in zip(texts, labels):
        if y in SMALLTALK:
            smalltalk_vocab.update(t.split())

    intents = {it["tag"]: {"question": it["question"], "answer": it["answer"]}
               for it in kb["intents"]}
    MODEL_DIR.mkdir(exist_ok=True)
    artifact = {
        "pipeline": best,
        "corrector": corrector,
        "threshold": threshold,
        "intents": intents,
        "domain_vocab": domain_vocab,
        "smalltalk_vocab": smalltalk_vocab,
        "kb_version": kb["meta"]["version"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, out_path)

    report = {
        "kb_version": kb["meta"]["version"],
        "n_training_phrasings": len(texts),
        "n_intents": len(set(labels)),
        "cv_folds": 5,
        "best_cv_macro_f1": round(search.best_score_, 4),
        "oof_intent_accuracy": round(oof_acc, 4),
        "best_params": pretty_params(search.best_params_),
        "fallback_threshold": threshold,
        "oof_decision_accuracy_at_threshold": round(thr_acc, 4),
        "threshold_curve": curve,
        "trained_at": artifact["trained_at"],
    }
    out_path.with_name(out_path.stem + "_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.extra:
        print(f"Saved experimental model to {out_path}")
        return
    # Also export the knowledge base as a flat CSV (question, answer, source).
    with open(ROOT / "data" / "faq.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["intent", "question", "answer", "n_training_phrasings", "source"])
        for it in kb["intents"]:
            w.writerow([it["tag"], it["question"], it["answer"], len(it["patterns"]),
                        "self-created (fictional university, .example domain)"])
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
