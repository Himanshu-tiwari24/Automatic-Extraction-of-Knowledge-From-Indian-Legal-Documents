import streamlit as st
import pdfplumber
import io
import re
import pickle
import numpy as np
import pandas as pd
import torch
from transformers import pipeline, AutoTokenizer, PegasusForConditionalGeneration

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="Legal Summarizer & Verdict Predictor", layout="wide")

# --------------------------------------------------
# CUSTOM CSS FOR UI
# --------------------------------------------------
st.markdown("""
<style>
    .title {
        font-size: 40px;
        font-weight: 900;
        color: #1a3c57;
    }
    .section-box {
        background: white;
        padding: 22px;
        border-radius: 12px;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS USING CACHE (Fix double loading)
# --------------------------------------------------
@st.cache_resource
def load_pegasus():
    tokenizer = AutoTokenizer.from_pretrained("google/pegasus-cnn_dailymail", use_fast=True)
    summarizer = pipeline(
        "summarization",
        model=PegasusForConditionalGeneration.from_pretrained("google/pegasus-cnn_dailymail"),
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    return tokenizer, summarizer

@st.cache_resource
def load_verdict_model():
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("ensemble_models.pkl", "rb") as f:
        saved = pickle.load(f)
    return vectorizer, saved["models"]

# Load models once
tokenizer, summarizer = load_pegasus()
vectorizer, models = load_verdict_model()

# --------------------------------------------------
# CLEANING
# --------------------------------------------------
def clean_legal(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^A-Za-z0-9 .,;:()'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# --------------------------------------------------
# PDF TEXT EXTRACTION
# --------------------------------------------------
def extract_pdf_text(file):
    pdf_bytes = file.read()
    pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for pg in pdf.pages:
            pages.append(pg.extract_text() or "")
    return "\n".join(pages)

# --------------------------------------------------
# SUMMARIZER
# --------------------------------------------------
MODEL_MAX_LEN = 1024
CHUNK_TOKENS = MODEL_MAX_LEN - 50

def chunk_by_tokens(text, max_tokens=950):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [tokenizer.decode(ids[i:i+max_tokens]) for i in range(0, len(ids), max_tokens)]

def summarize(text):
    chunks = chunk_by_tokens(text)
    chunk_summaries = [
        summarizer(c, max_length=80, min_length=25)[0]["summary_text"]
        for c in chunks
    ]
    combined = " ".join(chunk_summaries)
    final = summarizer(combined, max_length=120, min_length=40)[0]["summary_text"]
    return final

# --------------------------------------------------
# VERDICT ENSEMBLE
# --------------------------------------------------
def ensemble_predict(text):
    X = vectorizer.transform([text])
    preds = np.array([m.predict(X)[0] for m in models])
    values, counts = np.unique(preds, return_counts=True)
    return values[np.argmax(counts)]

# --------------------------------------------------
# UI
# --------------------------------------------------
st.markdown('<p class="title">📘 Legal Summarizer & Verdict Predictor</p>', unsafe_allow_html=True)
st.write("Upload a legal PDF to generate a cleaned summary + predicted verdict.")

pdf_file = st.file_uploader("📄 Upload PDF", type=["pdf"])

if pdf_file:
    with st.spinner("Extracting text..."):
        raw_text = extract_pdf_text(pdf_file)

    st.success(f"✔ Extracted {len(raw_text.split())} words")

    with st.spinner("Summarizing using PEGASUS..."):
        summary = summarize(raw_text)
        cleaned = clean_legal(summary)

    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("📝 Cleaned Executive Summary")
    st.write(cleaned)
    st.markdown('</div>', unsafe_allow_html=True)

    with st.spinner("Predicting verdict..."):
        verdict = ensemble_predict(cleaned)

    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("⚖️ Predicted Verdict")
    st.success(verdict)
    st.markdown('</div>', unsafe_allow_html=True)

    # Download CSV
    df = pd.DataFrame([{
        "executive_summary_cleaned": cleaned,
        "predicted_verdict": verdict
    }])

    st.download_button("⬇ Download Result", df.to_csv(index=False), "result.csv", "text/csv")
