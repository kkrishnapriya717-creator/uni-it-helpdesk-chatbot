# University IT Helpdesk FAQ chatbot - Multinomial Naive Bayes

A small FAQ chatbot for a (fictional) university IT helpdesk, built from scratch with
scikit-learn. No chatbot platform (DialogFlow, Rasa, Bot Framework…) is used.

**Pipeline:** user question → normalisation + self-built spelling corrector → **Multinomial Naive Bayes**
intent classifier (word + character n-gram TF-IDF features) → answer from the knowledge base,
or a safe fallback ("I don't have that information, contact the IT Helpdesk") when the question is out of scope
or the model is not confident.

| | |
|---|---|
| Intents | 16 IT FAQ topics + greeting / thanks / goodbye + `out_of_scope` (20 classes) |
| Training data | 486 hand-written phrasings (`data/faq.json`) |
| Held-out test | 54 unseen phrasings (`data/test_phrasings.csv`), never used for training |
| 5-fold CV (training set) | macro-F1 0.84 |
| Held-out accuracy | 90.7 % (same with synthetic typos) |
| 20-question benchmark | **18 / 20** (Direct 5/5, Paraphrased 5/5, Noisy 5/5, Unanswerable 3/5) |

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/kkrishnapriya717-creator/uni-it-helpdesk-chatbot.git
cd uni-it-helpdesk-chatbot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py                # trains and saves models/nb_model.joblib (~10 s)
python chat.py                     # console chatbot
```

A trained model is already included in `models/`, so `python chat.py` works without retraining.

Other ways to run it:

```bash
python chat.py --debug             # also shows intent, confidence and the spell-corrected text
python chat.py --demo              # runs 6 demo questions (5 answered + 1 out of scope)
python app.py                      # web UI -> open http://127.0.0.1:5000
```

> Windows PowerShell: if activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first,
> and use `python -m pip install -r requirements.txt` if `pip.exe` is blocked.

### Web app features

* **Confidence threshold slider** (default 0.22, the value tuned during training and used for the benchmark).
  Raise it and the bot refuses more often; lower it and it guesses more. Out-of-scope questions and questions with
  no IT words are still refused at any threshold.
* **"Did you mean...?"** When the bot is unsure (confidence < 0.7) or refuses, it lists the most likely FAQ topics
  as buttons. Clicking one shows that answer.
* **Show intent and confidence**: displays the predicted intent, probability, spell-corrected text and top-3 intents.
* **`/faq` page**: lists all 16 topics and answers in the knowledge base.

Commands inside the console: `/debug` toggles details, `/quit` exits.

## Example questions to try

| Question | Intent |
|---|---|
| How do I reset my university password? | password_reset |
| how to conect to eduraom wifi | wifi_eduroam (typos fixed) |
| I bought a new phone. How do I move my sign-in approvals to it? | mfa_setup |
| I'm at home and the library journal databases won't open. What do I need? | vpn |
| How can I print on campus? | printing |
| Can I get Word and Excel for free? | office365 |
| My account is locked | account_locked |
| I got a suspicious email asking for my password | phishing |
| What will the weather be like tomorrow? | fallback (out of scope) |

## Reproduce the evaluation

```bash
python src/check_leakage.py              # no test/benchmark question duplicates a training phrasing
python src/evaluate.py                   # held-out accuracy, typo robustness, confusion matrix -> reports/
python benchmark/run_benchmark.py        # 20-question benchmark -> benchmark/benchmark_results.csv + filled Excel
python tests/test_chatbot.py             # smoke tests (or: python -m pytest -q)

# Improvement experiment (v1.2, hard-negative training phrasings), compared with v1.1:
python src/train.py --extra experiments/hard_negatives.json --out models/experimental_v1_2.joblib
python experiments/compare_v1_1_v1_2.py
```

## How it works

1. **Preprocessing** (`src/preprocess.py`): lower-casing, accent and URL stripping, contraction expansion
   (`can't → can not`), synonym unification (`wi-fi → wifi`, `2fa → mfa`, `e-mail → email`).
2. **Spelling correction**: every word not in the training vocabulary is replaced by the most frequent training word
   within Damerau-Levenshtein distance 1 (4-5 letters) or 2 (6+ letters). Words of 3 letters or fewer are never changed.
3. **Features**: word 1-2-grams (with a custom stop-word list) + character 2-4-grams (`char_wb`), sublinear TF-IDF.
4. **Classifier**: `MultinomialNB`. The feature set and the smoothing `alpha` were chosen by a grid search with
   stratified 5-fold cross-validation (best: alpha = 0.1).
5. **Fallback** (`src/chatbot.py`): the bot does not answer if (a) the top class is `out_of_scope`,
   (b) the top posterior is below 0.22 (threshold picked from out-of-fold CV probabilities) or
   (c) the question contains no known IT word.

## Repository layout

```
data/faq.json                 knowledge base: intents, answers, training phrasings, source note
data/faq.csv                  the same Q&A as a flat CSV (generated by train.py)
data/test_phrasings.csv       held-out phrasings (not used for training)
src/preprocess.py             normaliser + spelling corrector
src/train.py                  grid search, threshold selection, final training
src/chatbot.py                FAQBot class (inference + fallback logic)
src/evaluate.py               held-out evaluation, typo ablation, confusion matrix
src/check_leakage.py          train/test overlap check
chat.py                       console interface
app.py, templates/index.html  Flask web interface
benchmark/                    20 benchmark questions, runner, results, completed Excel template
experiments/                  v1.2 hard-negative experiment and comparison
models/                       trained model + training report
reports/                      evaluation outputs, demo transcript, web UI screenshot
tests/test_chatbot.py         smoke tests
```

## Data source

The knowledge base is **self-created and fictional**. It is modelled on typical university IT helpdesk FAQ pages,
but every rule, price, room and phone number is invented, and all links use the reserved `.example` domain.
It contains no personal data. License: CC BY 4.0.

## Known limitations

* Naive Bayes is closed-world: a strong IT word ("eduroam", "computer") can pull an off-topic or status question
  into a how-to intent (benchmark N1, N4). The v1.2 experiment with hard negatives fixes the out-of-scope cases,
  but live-status questions about a named service ("Is Moodle down?") still fail.
* The spelling corrector only knows the training vocabulary, so it sometimes "corrects" valid English words
  (`hall → all`, `science → since`, `cracked → hacked`).
* The bot cannot check live systems or user accounts. It only returns stored FAQ answers.
