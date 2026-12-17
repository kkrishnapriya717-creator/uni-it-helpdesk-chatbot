"""Minimal Flask web interface.  Run:  python app.py  ->  open http://127.0.0.1:5000

Routes
  /              chat page (threshold slider, "Did you mean...?" suggestions)
  /faq           all FAQ topics and answers (the knowledge base)
  /api/chat      POST {"message": str, "threshold": float (optional)}
  /api/answer    POST {"intent": str}  -> stored answer for a suggested topic
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chatbot import FAQBot  # noqa: E402

app = Flask(__name__)
bot = FAQBot()

SUGGEST_BELOW = 0.7   # show "Did you mean...?" when confidence is below this


def read_threshold(value):
    try:
        return min(max(float(value), 0.0), 0.99)
    except (TypeError, ValueError):
        return bot.threshold


@app.get("/")
def index():
    return render_template("index.html", default_threshold=bot.threshold)


@app.get("/faq")
def faq():
    return render_template("faq.html", items=bot.faq_list())


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("message", ""))[:500]
    threshold = read_threshold(payload.get("threshold"))
    r = bot.respond(text, threshold=threshold)
    data = r.to_dict()
    data["threshold"] = threshold
    data["top3"] = bot.top_k(text, 3)
    data["suggestions"] = (bot.suggestions(text)
                           if r.intent == "FALLBACK" or r.confidence < SUGGEST_BELOW else [])
    # don't suggest the topic we already answered with
    data["suggestions"] = [s for s in data["suggestions"] if s["intent"] != r.intent]
    return jsonify(data)


@app.post("/api/answer")
def answer():
    intent = str((request.get_json(silent=True) or {}).get("intent", ""))
    text = bot.answer_for(intent)
    if text is None:
        return jsonify({"error": "unknown intent"}), 404
    return jsonify({"intent": intent, "answer": text})


if __name__ == "__main__":
    app.run(debug=False)
