"""
Demo: rank the five options of a multiple choice question.

    streamlit run deployment/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smartmcq.data import OPTIONS, load  # noqa: E402
from smartmcq.predictor import Predictor  # noqa: E402
from smartmcq.report import results_table  # noqa: E402

EXAMPLE = ("What process do plants use to turn light into chemical energy?",
           ["Respiration", "Fermentation", "Photosynthesis", "Transpiration", "Glycolysis"])


@st.cache_resource(show_spinner="Training the model (under a minute, first visit only)...")
def predictor():
    return Predictor(load("train"))


st.set_page_config(page_title="Smart MCQ Solver")
st.title("Smart MCQ Solver")
st.warning("A learning project, not a reliable answer key. On questions unlike its training data the model "
           "puts the right answer first about 40% of the time (guessing: 20%).")

with st.form("question"):
    prompt = st.text_area("Question", EXAMPLE[0])
    options = [st.text_input(f"Option {letter}", text) for letter, text in zip(OPTIONS, EXAMPLE[1])]
    asked = st.form_submit_button("Rank the options")

if asked:
    try:
        scores = predictor()(prompt, options)
    except ValueError as error:
        st.error(str(error))
    else:
        for place, i in enumerate(scores.argsort()[::-1][:3], start=1):
            st.write(f"{place}. **{OPTIONS[i]}** — {options[i]}")
            st.progress(float(scores[i]), text=f"model score {scores[i]:.2f}")
        longest = max(range(5), key=lambda i: len(options[i]))
        st.caption(f"For comparison, the rule 'pick the longest option' would answer {OPTIONS[longest]}.")

st.subheader("What the experiments found")
st.caption("MAP@3, five-fold cross-validation on the training set; random guessing is 0.367. "
           "'Grouped' keeps related questions in the same fold; 'random' does not.")
st.table(results_table())
