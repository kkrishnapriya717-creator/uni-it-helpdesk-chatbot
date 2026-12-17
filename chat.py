"""Console interface for the University IT Helpdesk FAQ chatbot.

Usage:
    python chat.py            # interactive chat
    python chat.py --debug    # also show intent, confidence and corrected text
    python chat.py --demo     # run 5 demo questions and exit

Commands inside the chat: /debug (toggle details), /quit
"""
import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chatbot import FAQBot  # noqa: E402

DEMO = [
    "How do I reset my university password?",
    "how to conect to eduraom wifi",
    "I bought a new phone. How do I move my sign-in approvals to it?",
    "I'm at home and the library journal databases won't open. What do I need?",
    "How can I print on campus?",
    "What will the weather be like in Vilnius tomorrow?",
]


def show(bot, q, debug):
    r = bot.respond(q)
    print("Bot:", textwrap.fill(r.answer, 100, subsequent_indent="     "))
    if debug:
        print(f"     [intent={r.intent}  top={r.top_intent}  p={r.confidence:.2f}  "
              f"corrected='{r.corrected}'  reason={r.reason}]")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    bot = FAQBot()
    debug = args.debug

    if args.demo:
        for q in DEMO:
            print("You:", q)
            show(bot, q, True)
        return

    print("University IT Helpdesk bot (Multinomial Naive Bayes). Type /quit to exit, /debug for details.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if q.lower() == "/debug":
            debug = not debug
            print(f"(debug {'on' if debug else 'off'})\n")
            continue
        show(bot, q, debug)


if __name__ == "__main__":
    main()
