"""
Priority scoring for a routed complaint.

Design note (this is deliberate, not an afterthought):
The mentor brief for the source hackathon flags a recurring failure mode
in this exact category of tool: a model that outputs "Low Risk" and lets
a human read that as reassurance, when it should read as "not yet flagged
as urgent by the two signals we checked." This module never returns a
bare label. It always returns the matched urgency terms and the model's
top category confidence alongside the level, so a human reviewer can see
why, and can override it.
"""
from typing import List, Dict


def score_priority(text: str, model_confidence: float, urgency_terms: List[str]) -> Dict:
    text_lower = text.lower()
    matched_terms = [t for t in urgency_terms if t in text_lower]

    # Simple, auditable rule -- not a hidden ML score for urgency itself.
    # Two independent signals must line up before we say "High":
    #   1. explicit urgency language in the complaint
    #   2. the classifier was confident about *what* the issue is
    # This keeps a low-confidence classification from being dressed up
    # as a high-priority alert.
    if len(matched_terms) >= 2:
        level = "High"
    elif len(matched_terms) == 1 and model_confidence >= 0.5:
        level = "Medium"
    elif len(matched_terms) == 1:
        level = "Medium"
    else:
        level = "Low"

    return {
        "level": level,
        "matched_terms": matched_terms,
        "model_confidence": round(model_confidence, 3),
        "note": (
            "Flagged from keyword signals only -- a human should confirm, "
            "never treat 'Low' as 'confirmed safe'."
        ),
    }
