"""Run the 20-question benchmark and fill in the course Excel template.

Expected answers / acceptable outcomes were written in benchmark_questions.csv
BEFORE the model was trained or tested. Score rule (from the template):
  1 = the chatbot returns the answer for the expected fact (answerable), or
      acknowledges it lacks the information / points to a suitable source
      without inventing an answer (unanswerable); otherwise 0.
The automatic score below implements that rule through the 'acceptable'
column; every row was also checked by hand (see the explanation column).

Run:  python benchmark/run_benchmark.py [--template FAQ_Benchmark_EN.xlsx]
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chatbot import FAQBot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(ROOT / "benchmark" / "FAQ_Benchmark_EN_template.xlsx"))
    ap.add_argument("--out", default=str(ROOT / "benchmark" / "FAQ_Benchmark_EN_completed.xlsx"))
    ap.add_argument("--notes", default=str(ROOT / "benchmark" / "explanations.json"))
    args = ap.parse_args()

    bot = FAQBot()
    rows = list(csv.DictReader(open(ROOT / "benchmark" / "benchmark_questions.csv", encoding="utf-8")))
    notes = json.loads(Path(args.notes).read_text(encoding="utf-8")) if Path(args.notes).exists() else {}

    out = []
    for r in rows:
        rep = bot.respond(r["question"])
        ok = int(rep.intent in r["acceptable"].split("|"))
        out.append({**r, "decision": rep.intent, "top_intent": rep.top_intent,
                    "confidence": round(rep.confidence, 3), "corrected": rep.corrected,
                    "reason": rep.reason, "response": rep.answer, "score": ok})

    with open(ROOT / "benchmark" / "benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    groups = {}
    for o in out:
        groups.setdefault(o["group"], []).append(o["score"])
    for g, s in groups.items():
        print(f"{g:13s} {sum(s)}/5")
    print(f"{'Total':13s} {sum(o['score'] for o in out)}/20")
    for o in out:
        print(f"{o['id']} {o['score']} {o['decision']:18s} p={o['confidence']:.2f} | {o['question']} -> '{o['corrected']}'")

    if Path(args.template).exists():
        import openpyxl
        wb = openpyxl.load_workbook(args.template)
        ws = wb["Test cases"]
        for i, o in enumerate(out):
            row = 6 + i
            assert ws.cell(row, 1).value == o["id"], (ws.cell(row, 1).value, o["id"])
            ws.cell(row, 3).value = o["question"]
            ws.cell(row, 4).value = o["expected_answer"]
            ws.cell(row, 5).value = (f"{o['response']}\n[intent: {o['decision']}, p={o['confidence']:.2f}"
                                     f"{', top guess: ' + o['top_intent'] if o['decision'] == 'FALLBACK' else ''}]")
            ws.cell(row, 6).value = o["score"]
            ws.cell(row, 7).value = notes.get(o["id"], "")
        import math
        from openpyxl.styles import Alignment
        top_wrap = Alignment(wrap_text=True, vertical="top")
        widths = {c: ws.column_dimensions[c].width or 10 for c in "ABCDEFG"}
        for i in range(len(out)):
            row = 6 + i
            lines = max(math.ceil(len(str(ws.cell(row, col).value or "")) * 1.15 / widths[ws.cell(row, col).column_letter])
                        for col in (3, 4, 5, 7))
            ws.row_dimensions[row].height = max(30, 15 * lines)
        res = wb["Results"]
        meta = notes.get("_meta", {})
        fields = [(12, "E", meta.get("topic", "")), (13, "E", meta.get("version", "")),
                  (14, "E", meta.get("settings", date.today().isoformat())),
                  (48, "G", meta.get("where_failed", "")), (51, "G", meta.get("change", "")),
                  (54, "G", meta.get("test_plan", ""))]
        for r, last, text in fields:
            res[f"C{r}"] = text
            res.merge_cells(f"C{r}:{last}{r}")
            res[f"C{r}"].alignment = top_wrap
            width = sum(res.column_dimensions[c].width for c in "CDEFG"[: "CDEFG".index(last) + 1])
            res.row_dimensions[r].height = max(30, 15 * math.ceil(len(text) * 1.15 / width))
        wb.save(args.out)
        print("Saved", args.out)


if __name__ == "__main__":
    main()
