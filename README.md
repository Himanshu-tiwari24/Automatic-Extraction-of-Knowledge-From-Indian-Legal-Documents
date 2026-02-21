# 📘 Automatic Extraction of Knowledge from Indian Legal Documents

## 🔍 Project Overview
This project focuses on automated knowledge extraction from Indian legal judgments using Natural Language Processing (NLP) and Machine Learning techniques.

The system performs:

- 📄 PDF Text Extraction  
- 🧹 Text Cleaning & Preprocessing  
- ✂️ Abstractive Summarization using PEGASUS  
- ⚖️ Verdict Prediction using Ensemble Machine Learning Models  

The goal is to assist legal professionals and researchers in quickly understanding long judicial documents and predicting case outcomes.

---

## 🎯 Problem Statement
Indian legal judgments are often lengthy and complex. Manual analysis is time-consuming and cognitively demanding.  
This project proposes an automated AI-based pipeline to:

1. Extract structured text from legal PDFs
2. Generate concise summaries
3. Predict verdict categories such as:
   - Conviction
   - Acquittal
   - Dismissed

---

## 🏗️ Project Workflow

### 1️⃣ PDF Text Extraction
- Extracted text from legal case PDFs using PyMuPDF / pdfplumber

### 2️⃣ Data Cleaning
- Removed special characters, numbering patterns, URLs
- Normalized text
- Shuffled and balanced dataset

### 3️⃣ Dataset Preparation
- Balanced sampling across verdict categories
- Label generation based on legal outcome keywords

### 4️⃣ Summarization
- PEGASUS Transformer Model (`google/pegasus-cnn_dailymail`)
- Chunk-based summarization for long documents

### 5️⃣ Verdict Prediction
- TF-IDF Vectorization
- Ensemble ML models
- Majority voting strategy

---

## 🧠 Technologies Used

### Programming
- Python

### NLP & ML
- Transformers (HuggingFace)
- Scikit-learn
- Ensemble Learning
- TF-IDF Vectorizer

### Libraries
- Pandas
- NumPy
- Torch
- pdfplumber
- PyMuPDF

---

## 📂 Project Structure

```
Automatic-Extraction-of-Knowledge-From-Indian-Legal-Documents/
│
├── app.py
├── 1000case.py
├── clean.py
├── check.py
├── pdftotext.py
├── requirements.txt
├── README.md
└── data/
```

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Himanshu-tiwari24/Automatic-Extraction-of-Knowledge-From-Indian-Legal-Documents.git
```

### 2️⃣ Navigate to Folder
```bash
cd Automatic-Extraction-of-Knowledge-From-Indian-Legal-Documents
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📊 Model Output
- Cleaned Executive Summary
- Predicted Verdict
- Downloadable CSV Result

---

## 🔮 Future Improvements
- SHAP for model explainability
- Hyperparameter tuning
- Fine-tuning PEGASUS on Indian legal dataset
- Deployment on cloud platform

---

## 👨‍💻 Author

**Himanshu Tiwari**  
M.Sc. Student | Data Science & NLP Enthusiast  
GitHub: https://github.com/Himanshu-tiwari24

---

⭐ If you found this project useful, please consider giving it a star!
