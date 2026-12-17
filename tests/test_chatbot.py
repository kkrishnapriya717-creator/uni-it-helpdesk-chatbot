"""Smoke tests: python -m pytest -q   (or python tests/test_chatbot.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chatbot import FAQBot  # noqa: E402
from preprocess import SpellCorrector, damerau_levenshtein, normalize  # noqa: E402

bot = FAQBot()


def test_five_demo_questions():
    cases = {
        "How do I reset my university password?": "password_reset",
        "How do I connect to the eduroam Wi-Fi?": "wifi_eduroam",
        "How do I set up multi-factor authentication?": "mfa_setup",
        "How can I print on campus?": "printing",
        "How do I connect to the university VPN?": "vpn",
    }
    for q, intent in cases.items():
        assert bot.respond(q).intent == intent, q


def test_typos_are_corrected():
    assert bot.respond("how do i rest my pasword?").intent == "password_reset"


def test_out_of_scope_fallback():
    assert bot.respond("What will the weather be like in Vilnius tomorrow?").intent == "FALLBACK"


def test_threshold_override():
    q = "I need a paper copy of my thesis draft. Where can I get that done at the university?"
    assert bot.respond(q).intent == "printing"                 # default threshold 0.22
    assert bot.respond(q, threshold=0.5).intent == "FALLBACK"  # stricter threshold refuses
    assert bot.suggestions(q)[0]["intent"] == "printing"


def test_preprocessing():
    assert normalize("Can't connect to Wi-Fi!") == "can not connect to wifi"
    assert damerau_levenshtein("eduraom", "eduroam") == 1
    sc = SpellCorrector().fit(["connect to eduroam"])
    assert sc.correct("conect to eduraom") == "connect to eduroam"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
