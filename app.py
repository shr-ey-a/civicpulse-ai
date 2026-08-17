"""
CivicPulse AI -- Citizen Complaint Classifier & Priority Router

A mini-project inspired by the "Code for Communities" hackathon brief
(Strong Institutions track), where 18 of 39 teams were independently
building pieces of the same civic-complaint pipeline. This app covers
the "classify and route" + "prioritise what to act on" stages, with the
explainability and human-override safeguards the brief calls for.
"""
import os
import joblib
import streamlit as st

from utils.priority import score_priority
from utils.explain import top_contributing_words

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "civicpulse_model.joblib")

st.set_page_config(
    page_title="CivicPulse AI",
    page_icon="\U0001F4E2",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


SAMPLE_COMPLAINTS = [
    "-- pick a sample complaint --",
    "There is a large pothole on Avinashi Road that has been there for two weeks.",
    "An open manhole on Gandhipuram has no barricade and is a serious accident risk. "
    "A child was almost injured because of this yesterday.",
    "Garbage has not been collected on RS Puram for over a month, it's overflowing onto the street.",
    "My application submitted at the Town Hall office a week ago still shows no status update.",
    "Sewage water is backing up onto Ukkadam due to a blocked drain. This is an emergency "
    "and needs immediate attention.",
]

CATEGORY_LABELS = {
    "Pothole": "Pothole",
    "Streetlight": "Streetlight",
    "Garbage_Waste": "Garbage / Waste",
    "Water_Supply": "Water Supply",
    "Drainage_Flooding": "Drainage / Flooding",
    "Sanitation_PublicHealth": "Sanitation / Public Health",
    "Illegal_Construction": "Illegal Construction",
    "Noise_Pollution": "Noise Pollution",
    "Public_Safety": "Public Safety",
    "Government_Services": "Government Services",
}

PRIORITY_COLORS = {"High": "#e03131", "Medium": "#f59f00", "Low": "#2f9e44"}


def main():
    st.title("\U0001F4E2 CivicPulse AI")
    st.caption(
        "Classify a citizen complaint, route it to the right department, "
        "and flag it for human review -- with the reasoning always shown."
    )

    bundle = load_model()
    pipeline = bundle["pipeline"]
    department_map = bundle["department_map"]
    urgency_terms = bundle["urgency_terms"]

    sample_choice = st.selectbox("Try a sample complaint", SAMPLE_COMPLAINTS)
    default_text = "" if sample_choice == SAMPLE_COMPLAINTS[0] else sample_choice

    text = st.text_area(
        "Citizen complaint text",
        value=default_text,
        height=120,
        placeholder="e.g. The streetlight near Sector 4 has not worked for two weeks...",
    )

    analyze = st.button("Classify & Route", type="primary")

    if analyze:
        if not text.strip():
            st.warning("Please enter or select a complaint first.")
            return

        probs = pipeline.predict_proba([text])[0]
        classes = pipeline.named_steps["clf"].classes_
        best_idx = probs.argmax()
        predicted_label = classes[best_idx]
        confidence = probs[best_idx]

        department = department_map.get(predicted_label, "General Grievance Cell")
        priority = score_priority(text, confidence, urgency_terms)
        contributions = top_contributing_words(pipeline, text, predicted_label)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted category", CATEGORY_LABELS.get(predicted_label, predicted_label))
            st.metric("Model confidence", f"{confidence * 100:.1f}%")
        with col2:
            st.metric("Route to", department)
            color = PRIORITY_COLORS[priority["level"]]
            st.markdown(
                f"**Priority flag:** "
                f"<span style='background-color:{color}; color:white; padding:3px 10px; "
                f"border-radius:6px; font-weight:600;'>{priority['level']}</span>",
                unsafe_allow_html=True,
            )

        st.caption(
            f"\u26A0\uFE0F {priority['note']}"
        )

        with st.expander("Why this priority level?", expanded=priority["level"] != "Low"):
            if priority["matched_terms"]:
                st.write("Urgency terms detected in the text:")
                st.write(", ".join(f"`{t}`" for t in priority["matched_terms"]))
            else:
                st.write("No urgency terms detected. This does **not** mean the issue is minor -- "
                         "it means our two checked signals didn't fire. A human should still glance at it.")
            st.write(f"Category-classification confidence: **{priority['model_confidence'] * 100:.1f}%**")

        with st.expander("Why this category? (word-level explanation)"):
            if contributions:
                st.write("Words in this complaint that most pushed the model toward "
                         f"**{CATEGORY_LABELS.get(predicted_label, predicted_label)}**:")
                for word, weight in contributions:
                    st.write(f"- `{word}`  (weight: {weight:.3f})")
            else:
                st.write("No strong single-word signal -- classification relied on a broader pattern.")

        with st.expander("Full confidence breakdown across all categories"):
            sorted_pairs = sorted(zip(classes, probs), key=lambda p: p[1], reverse=True)
            for label, p in sorted_pairs:
                st.write(f"{CATEGORY_LABELS.get(label, label)}: {p * 100:.1f}%")

        st.divider()
        st.caption(
            "This is a hackathon-style MVP: a synthetic training set of 250 template-based "
            "complaints, not real municipal data. See the README for known limitations."
        )


if __name__ == "__main__":
    main()
