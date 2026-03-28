# 🎯 Sentiment & Emotion Analyzer

An AI-powered Streamlit web application that analyzes product reviews for **sentiment**, **emotion**, and **star ratings** using Hugging Face Transformer models.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)

---

## ✨ Features

| Feature | Description |
|---|---|
| **Single Review Analysis** | Instant sentiment, emotion & rating prediction for any text |
| **Batch File Upload** | Upload CSV/XLSX files for bulk analysis |
| **Interactive Dashboards** | Pie charts, bar graphs, radar plots, trend lines (Plotly) |
| **Word Cloud** | Frequent terms visualization |
| **Keyword Highlighting** | Positive vs negative keyword detection |
| **Purchase Recommendation** | AI verdict: buy or skip? |
| **CSV Export** | Download all analysis results |

---

## 🤖 Models Used

1. **Star Rating**: [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) — Predicts 1–5 star ratings
2. **Emotion**: [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) — Detects 7 emotions (joy, anger, sadness, fear, disgust, surprise, neutral)

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd s2_calude_anti

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

### 3. (Optional) Test with Sample Data

Upload the included `sample_reviews.csv` in the **Batch Analysis** tab.

---

## 📁 Project Structure

```
s2_calude_anti/
├── .streamlit/
│   └── config.toml        # Streamlit theme & config
├── app.py                  # Main Streamlit application
├── utils.py                # Model loading, analysis, recommendations
├── sample_reviews.csv      # Sample data for testing
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 📊 App Sections

### 📝 Single Review
- Text input for a product review
- Star rating prediction with confidence bar chart
- Emotion breakdown with horizontal bar chart
- Positive/negative keyword highlighting

### 📂 Batch Analysis
- Upload CSV or XLSX files
- Select the review text column
- Progress bar during analysis
- **Dashboard tabs:**
  - 📊 Sentiment — pie chart, bar chart, trend line
  - 🎭 Emotions — pie chart, radar plot
  - ⭐ Ratings — bar chart, histogram
  - ☁️ Word Cloud — frequent terms
- Purchase recommendation verdict
- Export results to CSV

---

## ☁️ Deployment

### Streamlit Cloud
1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set `app.py` as the entry point

### Hugging Face Spaces
1. Create a new Space (SDK: Streamlit)
2. Upload all project files
3. The app will auto-deploy

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **Streamlit** — Web framework
- **Hugging Face Transformers** — NLP models (PyTorch backend)
- **Plotly** — Interactive charts
- **Matplotlib** — Word cloud rendering
- **WordCloud** — Text visualization
- **Pandas** — Data manipulation

---

