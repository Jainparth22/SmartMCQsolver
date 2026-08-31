"""
Smart MCQ Solver — Streamlit Demo App
Roll No: 23f2003877
"""

import re
import warnings
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

OPTION_COLS = ["A", "B", "C", "D", "E"]

SEED_CORPUS = [
    "photosynthesis converts sunlight into glucose using chlorophyll in plant cells",
    "mitochondria produce atp through cellular respiration oxidative phosphorylation",
    "the nucleus contains dna and controls gene expression in eukaryotic cells",
    "ribosomes synthesize proteins by translating messenger rna sequences",
    "osmosis is diffusion of water across a semipermeable membrane",
    "newton third law every action has equal and opposite reaction",
    "covalent bond shares electrons between atoms in a molecule",
    "ionic bond transfers electrons between atoms forming charged ions",
    "evolution natural selection darwin survival of the fittest adaptation",
    "periodic table elements atomic number protons neutrons electrons",
    "electromagnetic spectrum visible light ultraviolet infrared radio waves",
    "gravitational force mass acceleration newton universal gravitation constant",
    "kinetic energy is half mass times velocity squared",
    "potential energy stored energy position height gravity",
    "chemical equilibrium forward reverse reaction rate equal concentration",
    "acid base ph hydrogen ions hydroxide concentration buffer solution",
    "dna double helix base pairs adenine thymine guanine cytosine",
    "cell division mitosis meiosis chromosomes sister chromatids spindle",
    "ecosystem food chain producer consumer decomposer energy flow",
    "refraction light bends passing medium different refractive index",
    "ohms law voltage current resistance electrical circuit",
    "thermodynamics entropy heat energy transfer first second law",
    "respiration oxygen carbon dioxide glucose atp energy cells",
    "vaccination immune system antibodies antigen pathogen response",
    "plate tectonics continental drift earthquake volcano lithosphere",
]

# ─── Preprocessing ─────────────────────────────────────────────────────────────

def clean_text(text):
    return re.sub(r"[^a-zA-Z0-9 ]", "", str(text)).lower().strip()

def strip_boilerplate(text):
    for p in [
        r"^pick the best possible answer:\s*",
        r"^determine the correct option:\s*",
        r"^identify the correct statement:\s*",
        r" among the listed options\.?\s*$",
        r" from the following choices\.?\s*$",
    ]:
        text = re.sub(p, "", str(text), flags=re.IGNORECASE).strip()
    return text

# ─── Load models (cached so they only load once) ───────────────────────────────

@st.cache_resource
def load_models():
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    tfidf.fit(SEED_CORPUS)
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    return tfidf, sbert

# ─── Scoring ───────────────────────────────────────────────────────────────────

def tfidf_scores(tfidf, prompt, options):
    p_vec = tfidf.transform([clean_text(strip_boilerplate(prompt))])
    return {
        label: float(sk_cosine(p_vec, tfidf.transform([clean_text(opt)]))[0][0])
        for label, opt in zip(OPTION_COLS, options)
    }

def sbert_scores(sbert, prompt, options):
    p_emb = sbert.encode([strip_boilerplate(prompt)], normalize_embeddings=True)[0]
    return {
        label: float(np.dot(p_emb, sbert.encode([str(opt)], normalize_embeddings=True)[0]))
        for label, opt in zip(OPTION_COLS, options)
    }

def top3(scores):
    return [k for k, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]]

# ─── Chart ─────────────────────────────────────────────────────────────────────

def make_chart(tf_sc, sb_sc):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="TF-IDF (From Scratch)",
        x=OPTION_COLS,
        y=[tf_sc[l] for l in OPTION_COLS],
        marker_color="#3498DB",
        text=[f"{tf_sc[l]:.3f}" for l in OPTION_COLS],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Sentence-BERT (Pretrained)",
        x=OPTION_COLS,
        y=[sb_sc[l] for l in OPTION_COLS],
        marker_color="#E74C3C",
        text=[f"{sb_sc[l]:.3f}" for l in OPTION_COLS],
        textposition="outside",
    ))
    fig.update_layout(
        title="Cosine Similarity Score per Option",
        xaxis_title="Option",
        yaxis_title="Cosine Similarity",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=80, b=40, l=40, r=20),
        height=420,
    )
    return fig

# ─── Streamlit App ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Smart MCQ Solver — 23f2003877",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Smart MCQ Solver")
st.markdown(
    "**Roll No:** 23f2003877 &nbsp;|&nbsp; "
    "**Kaggle Score:** 0.74272 MAP@3 &nbsp;|&nbsp; "
    "**Course:** Deep Learning Project (DLP)"
)
st.markdown("---")

# Load models with spinner
with st.spinner("Loading models... (first launch only, takes ~30 seconds)"):
    tfidf, sbert = load_models()

st.success("Models loaded. Enter a question below.")

# ─── Example Buttons ───────────────────────────────────────────────────────────
EXAMPLES = [
    {
        "label": "Example 1: Organelle (Biology)",
        "prompt": "Which organelle is responsible for producing ATP through cellular respiration?",
        "opts": ["Nucleus", "Mitochondria", "Ribosome", "Golgi Apparatus", "Endoplasmic Reticulum"],
    },
    {
        "label": "Example 2: Photosynthesis (Biology)",
        "prompt": "What process do plants use to convert sunlight into chemical energy?",
        "opts": ["Cellular Respiration", "Fermentation", "Photosynthesis", "Transpiration", "Oxidative Phosphorylation"],
    },
    {
        "label": "Example 3: DNA Bases (Chemistry)",
        "prompt": "Which of the following is NOT a base found in DNA?",
        "opts": ["Adenine", "Guanine", "Uracil", "Cytosine", "Thymine"],
    },
]

st.markdown("#### Try an example")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(ex["label"], use_container_width=True):
        st.session_state["prompt"] = ex["prompt"]
        st.session_state["opt_a"] = ex["opts"][0]
        st.session_state["opt_b"] = ex["opts"][1]
        st.session_state["opt_c"] = ex["opts"][2]
        st.session_state["opt_d"] = ex["opts"][3]
        st.session_state["opt_e"] = ex["opts"][4]

st.markdown("---")

# ─── Input Form ────────────────────────────────────────────────────────────────
st.markdown("#### Enter Question & Options")

prompt = st.text_area(
    "Question Prompt",
    value=st.session_state.get("prompt", ""),
    height=90,
    placeholder="Enter your MCQ question here...",
    key="prompt",
)

c1, c2 = st.columns(2)
opt_a = c1.text_input("Option A", value=st.session_state.get("opt_a", ""), key="opt_a")
opt_b = c2.text_input("Option B", value=st.session_state.get("opt_b", ""), key="opt_b")
opt_c = c1.text_input("Option C", value=st.session_state.get("opt_c", ""), key="opt_c")
opt_d = c2.text_input("Option D", value=st.session_state.get("opt_d", ""), key="opt_d")
opt_e = st.text_input("Option E", value=st.session_state.get("opt_e", ""), key="opt_e")

predict_clicked = st.button("🔍 Predict Top 3 Answers", type="primary", use_container_width=True)

# ─── Results ───────────────────────────────────────────────────────────────────
if predict_clicked:
    options = [opt_a, opt_b, opt_c, opt_d, opt_e]

    if not prompt.strip():
        st.error("Please enter a question.")
    elif any(not str(o).strip() for o in options):
        st.error("Please fill in all five options.")
    else:
        with st.spinner("Scoring options..."):
            tf_sc = tfidf_scores(tfidf, prompt, options)
            sb_sc = sbert_scores(sbert, prompt, options)

        tf_top = top3(tf_sc)
        sb_top = top3(sb_sc)

        st.markdown("---")
        st.markdown("### Results")

        r1, r2 = st.columns(2)
        r1.metric("TF-IDF Top Prediction", tf_top[0])
        r2.metric("Sentence-BERT Top Prediction", sb_top[0])

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**TF-IDF Cosine (From Scratch)**")
            tf_data = {
                "Option": tf_top,
                "Score": [f"{tf_sc[l]:.4f}" for l in tf_top],
            }
            st.table(tf_data)

        with col2:
            st.markdown("**Sentence-BERT (Pretrained)**")
            sb_data = {
                "Option": sb_top,
                "Score": [f"{sb_sc[l]:.4f}" for l in sb_top],
            }
            st.table(sb_data)

        st.plotly_chart(make_chart(tf_sc, sb_sc), use_container_width=True)

        with st.expander("Full Score Breakdown"):
            breakdown = {"Option": [], "Text": [], "TF-IDF Score": [], "TF-IDF Rank": [], "SBERT Score": [], "SBERT Rank": []}
            for label, opt in zip(OPTION_COLS, options):
                tf_r = sorted(tf_sc.values(), reverse=True).index(tf_sc[label]) + 1
                sb_r = sorted(sb_sc.values(), reverse=True).index(sb_sc[label]) + 1
                breakdown["Option"].append(label)
                breakdown["Text"].append(str(opt)[:50])
                breakdown["TF-IDF Score"].append(round(tf_sc[label], 4))
                breakdown["TF-IDF Rank"].append(tf_r)
                breakdown["SBERT Score"].append(round(sb_sc[label], 4))
                breakdown["SBERT Rank"].append(sb_r)
            st.dataframe(breakdown, use_container_width=True)

        st.info(
            "The final Kaggle submission uses an **XGBoost + LightGBM ensemble** "
            "trained on TF-IDF and SBERT similarity features with relative rank engineering, "
            "scoring **0.74272 MAP@3** (above the 0.73 cutoff)."
        )

st.markdown("---")
st.markdown(
    "**How it works:** Model 1 (TF-IDF, From Scratch) ranks options by term-frequency "
    "cosine similarity. Model 2 (Sentence-BERT, Pretrained) uses a 6-layer Transformer "
    "to compare dense 384-dim semantic embeddings. "
    "The ensemble model on Kaggle combines both signals with rank features via XGBoost + LightGBM."
)
