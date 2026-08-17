"""
Lightweight explainability for the TF-IDF + LogisticRegression pipeline.

Rather than pulling in a separate SHAP/LIME dependency for a single
linear model (where the weights ARE the explanation), we read the
coefficients directly: for the predicted class, which words in this
specific complaint had the largest positive weight. This is the same
idea behind LIME/SHAP's linear-surrogate explanations, applied natively.
"""
from typing import List, Tuple


def top_contributing_words(pipeline, text: str, predicted_label: str, top_n: int = 5) -> List[Tuple[str, float]]:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    class_idx = list(clf.classes_).index(predicted_label)
    coefs = clf.coef_[class_idx]

    # Vectorize just this complaint to see which of its features are non-zero
    vec = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()

    contributions = []
    for col_idx in vec.nonzero()[1]:
        weight = coefs[col_idx] * vec[0, col_idx]
        contributions.append((feature_names[col_idx], weight))

    contributions.sort(key=lambda pair: pair[1], reverse=True)
    return [c for c in contributions if c[1] > 0][:top_n]
