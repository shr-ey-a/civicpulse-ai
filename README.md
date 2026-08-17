# CivicPulse AI

**Citizen complaint classifier & priority router.**

A mini-project inspired by the *Code for Communities* hackathon brief
(Strong Institutions track), which noted that 18 of 39 teams there were
independently building pieces of the same civic-complaint pipeline —
intake, classify & route, deduplicate, prioritise, allocate, and close
the loop. This project focuses on two of those stages end-to-end:
**classify & route**, and **prioritise what to act on** — with the
explainability and human-override guardrails the brief calls for.

Try it: paste in (or select a sample) citizen complaint. The app:
1. Classifies it into one of 10 civic categories (pothole, streetlight,
   garbage, water supply, drainage/flooding, sanitation, illegal
   construction, noise, public safety, government services).
2. Routes it to the right municipal department.
3. Flags a priority level (Low / Medium / High) — always shown *with
   its reasoning*, never as a bare label a reader could mistake for
   "confirmed safe."
4. Explains itself: which words drove the classification, and the full
   confidence breakdown across every category.

## Why it's built this way

- **Logistic Regression over a black-box model, on purpose.** TF-IDF +
  Logistic Regression gives per-word, per-class coefficients for free,
  so "why this category?" is answered from the model's actual weights,
  not a bolted-on explainer.
- **Priority is a flag, not a verdict.** A separate, auditable rule
  combines an urgency-term lexicon with classification confidence. Two
  independent signals must line up before anything is marked "High,"
  and a "Low" result is always captioned as "not yet flagged," not "safe."
- **No hidden decisions.** Every screen shows the matched urgency words,
  the confidence score, and the top contributing terms — a reviewer can
  see exactly why the tool said what it said, and override it.

## Known limitations (read before demoing)

- The training data (`data/civic_complaints.csv`) is **synthetic** —
  250 template-generated complaints across 10 categories, not real
  municipal records. Held-out accuracy is artificially close to 100%
  because the templates are cleanly worded. Real complaint text (typos,
  code-switching, ambiguity) would be noisier and needs a real dataset
  before this goes anywhere near production.
- The urgency lexicon is hand-curated and English-only; it won't catch
  urgency expressed in Tamil or in phrasing outside the listed terms.
- No deduplication or allocation logic yet — those are the next two
  pipeline stages this project doesn't cover.

## Project structure

```
civicpulse-ai/
├── app.py                     # Streamlit app (entry point)
├── requirements.txt
├── data/
│   ├── generate_data.py       # synthetic dataset generator
│   └── civic_complaints.csv   # generated training data
├── model/
│   ├── train_model.py         # trains + saves the classifier
│   └── civicpulse_model.joblib
└── utils/
    ├── priority.py            # urgency + confidence -> priority flag
    └── explain.py             # word-level explanation from model weights
```

## Run it locally

```bash
git clone <your-repo-url>
cd civicpulse-ai
pip install -r requirements.txt

# (optional) regenerate data and retrain -- a trained model is already included
python3 data/generate_data.py
python3 model/train_model.py

streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Deploy it for free (Streamlit Community Cloud)

1. Push this repo to GitHub (see below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
   with your GitHub account.
3. Click **New app**, pick this repo, set the main file path to `app.py`,
   and click **Deploy**.
4. Streamlit Cloud installs `requirements.txt` and starts the app —
   you'll get a public `https://<something>.streamlit.app` URL to share.

No API keys or secrets are needed for this project, so deployment is
just those four steps.

## Push to GitHub

```bash
cd civicpulse-ai
git init
git add .
git commit -m "CivicPulse AI: complaint classifier & priority router"
git branch -M main
git remote add origin https://github.com/<your-username>/civicpulse-ai.git
git push -u origin main
```

---

*Built as a demonstration mini-project, referencing problem patterns
from the "Code for Communities" Tech for Good hackathon (Coimbatore,
Aug 2026) — not affiliated with or submitted to that event.*
