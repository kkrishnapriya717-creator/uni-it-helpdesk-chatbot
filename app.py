"""Minimal Flask web interface.  Run:  python app.py  ->  open http://127.0.0.1:5000"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chatbot import FAQBot  # noqa: E402

app = Flask(__name__)
bot = FAQBot()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    text = (request.get_json(silent=True) or {}).get("message", "")
    r = bot.respond(text[:500])
    data = r.to_dict()
    data["top3"] = bot.top_k(text[:500], 3)
    return jsonify(data)


if __name__ == "__main__":
    app.run(debug=False)
