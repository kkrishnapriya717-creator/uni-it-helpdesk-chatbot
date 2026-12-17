"""FAQ chatbot: user text -> normalise + spell-correct -> Naive Bayes intent -> answer."""
from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess  # noqa: E402,F401  (needed so joblib can unpickle SpellCorrector)
from preprocess import content_tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "nb_model.joblib"

FALLBACK_ANSWER = (
    "Sorry, I don't have information about that in the IT Helpdesk FAQ. "
    "I can help with passwords, account lock-outs, Wi-Fi (eduroam), MFA, VPN, e-mail, "
    "Microsoft 365, licensed software, OneDrive, Moodle, account activation, computer labs, "
    "phishing, service status and printing. For anything else, please contact the IT Helpdesk "
    "(helpdesk@uni.example, +370 5 000 0000, Mon-Fri 08:00-17:00) or the relevant university office."
)


@dataclass
class Reply:
    answer: str
    intent: str            # predicted intent or "FALLBACK"
    confidence: float      # NB posterior of the top intent
    top_intent: str        # raw top intent, even if we fell back
    corrected: str         # text after normalisation + spelling correction
    reason: str            # why this decision was taken

    def to_dict(self):
        return asdict(self)


class FAQBot:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"{model_path} not found - run `python src/train.py` first.")
        art = joblib.load(model_path)
        self.pipeline = art["pipeline"]
        self.corrector = art["corrector"]
        self.threshold = art["threshold"]
        self.intents = art["intents"]
        self.domain_vocab = art["domain_vocab"]
        self.smalltalk_vocab = art["smalltalk_vocab"]
        self.classes = [str(c) for c in self.pipeline.classes_]

    def top_k(self, text: str, k: int = 3):
        corrected = self.corrector.correct(text)
        proba = self.pipeline.predict_proba([corrected])[0]
        order = np.argsort(proba)[::-1][:k]
        return [(self.classes[i], float(proba[i])) for i in order]

    def respond(self, text: str, threshold: float | None = None) -> Reply:
        threshold = self.threshold if threshold is None else float(threshold)
        corrected = self.corrector.correct(text)
        if not corrected:
            return Reply("Please type a question.", "FALLBACK", 0.0, "-", corrected, "empty input")

        proba = self.pipeline.predict_proba([corrected])[0]
        i = int(np.argmax(proba))
        top, p = str(self.classes[i]), float(proba[i])

        content = content_tokens(corrected)
        known = [t for t in content if t in self.domain_vocab or t in self.smalltalk_vocab]

        def fallback(reason):
            return Reply(FALLBACK_ANSWER, "FALLBACK", p, top, corrected, reason)

        # 1) No single IT-domain word recognised -> do not guess.
        if content and not known:
            return fallback("no known domain words")
        # 2) The classifier itself says "this is not an IT question".
        if top == "out_of_scope":
            return fallback("classified as out_of_scope")
        # 3) Not confident enough.
        if p < threshold:
            return fallback(f"confidence {p:.2f} < threshold {threshold:.2f}")

        return Reply(self.intents[top]["answer"], top, p, top, corrected, "answered")

    NON_FAQ = {"out_of_scope", "greeting", "thanks", "goodbye"}

    def suggestions(self, text: str, k: int = 3, min_p: float = 0.05):
        """Most likely FAQ topics for a 'Did you mean...?' list."""
        out = []
        for tag, p in self.top_k(text, len(self.classes)):
            if tag in self.NON_FAQ or p < min_p:
                continue
            out.append({"intent": tag, "question": self.intents[tag]["question"], "p": round(p, 3)})
            if len(out) == k:
                break
        return out

    def answer_for(self, intent: str) -> str | None:
        item = self.intents.get(intent)
        return None if item is None or intent in self.NON_FAQ else item["answer"]

    def faq_list(self):
        return [(tag, v["question"], v["answer"]) for tag, v in self.intents.items()
                if tag not in self.NON_FAQ]
