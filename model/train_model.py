"""
Trains the CivicPulse AI complaint classifier.

Pipeline: TF-IDF (word + bigram) -> Logistic Regression (multinomial).
Chosen deliberately over a black-box model: LogisticRegression gives us
per-class, per-word coefficients for free, which powers the explainability
panel in the app (why did the model pick this category?) instead of a
model that just outputs a label with no reasoning trail.

Run: python3 train_model.py   (from the model/ folder)
Produces: civicpulse_model.joblib
"""
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "civic_complaints.csv")
MODEL_PATH = os.path.join(HERE, "civicpulse_model.joblib")

# Department lookup, kept alongside the model so the app can route
# a predicted category straight to the right desk.
DEPARTMENT_MAP = {
    "Pothole": "Roads & Highways",
    "Streetlight": "Electrical / Public Works",
    "Garbage_Waste": "Sanitation",
    "Water_Supply": "Water Board",
    "Drainage_Flooding": "Stormwater & Drainage",
    "Sanitation_PublicHealth": "Public Health",
    "Illegal_Construction": "Town Planning",
    "Noise_Pollution": "Enforcement",
    "Public_Safety": "Enforcement / Police Liaison",
    "Government_Services": "Administrative Services",
}

# Hand-curated urgency lexicon. This is intentionally NOT learned purely
# from text length/tone alone -- per the mentor brief's note that a
# priority score must be a flagged signal for a human, never a silent
# auto-decision. The model's confidence and this lexicon are combined,
# and the reasoning is always shown, never hidden.
URGENCY_TERMS = [
    "emergency", "immediate", "danger", "dangerous", "injured", "injury",
    "hurt", "collapse", "collapsing", "accident", "electrocution", "fire",
    "child", "children", "life", "risk", "urgent", "serious", "severe",
    "flooding", "flood", "unsafe", "exposed wire", "open manhole",
]


def main():
    df = pd.read_csv(DATA_PATH)
    X = df["complaint_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,
        )),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print("=== Held-out evaluation ===")
    print(classification_report(y_test, preds))

    # Refit on the full dataset before shipping, so the deployed model
    # has seen every example we have.
    pipeline.fit(X, y)

    joblib.dump({
        "pipeline": pipeline,
        "department_map": DEPARTMENT_MAP,
        "urgency_terms": URGENCY_TERMS,
        "labels": sorted(y.unique().tolist()),
    }, MODEL_PATH)

    print(f"\nSaved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
