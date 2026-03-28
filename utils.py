"""
Utility functions for Sentiment & Emotion Analysis App.
Handles model loading, text analysis, and data processing.
"""

import streamlit as st
import pandas as pd
import numpy as np
from transformers import pipeline
import re


# ──────────────────────────────────────────────
# Model Loading (cached for performance)
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    """Load the star-rating sentiment model (1-5 stars)."""
    return pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        top_k=None,
        truncation=True,
    )


@st.cache_resource(show_spinner=False)
def load_emotion_model():
    """Load the emotion classification model."""
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
        truncation=True,
    )


# ──────────────────────────────────────────────
# Single Review Analysis
# ──────────────────────────────────────────────

STAR_LABEL_MAP = {
    "1 star": 1, "2 stars": 2, "3 stars": 3, "4 stars": 4, "5 stars": 5,
}

EMOTION_EMOJI = {
    "joy": "😊",
    "anger": "😡",
    "disgust": "🤢",
    "fear": "😨",
    "sadness": "😢",
    "surprise": "😲",
    "neutral": "😐",
}

EMOTION_COLORS = {
    "joy": "#FFD700",
    "anger": "#FF4444",
    "disgust": "#9B59B6",
    "fear": "#E67E22",
    "sadness": "#3498DB",
    "surprise": "#2ECC71",
    "neutral": "#95A5A6",
}

SENTIMENT_COLORS = {
    "Positive": "#2ECC71",
    "Negative": "#E74C3C",
    "Neutral": "#F39C12",
}


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.strip()
    return text


def analyze_single_review(text: str) -> dict:
    """
    Analyze a single review and return sentiment scores,
    predicted rating, dominant emotion, and all emotion scores.
    """
    text = clean_text(text)
    if not text:
        return None

    sentiment_model = load_sentiment_model()
    emotion_model = load_emotion_model()

    # Sentiment / star-rating
    sent_results = sentiment_model(text[:512])[0]
    star_scores = {}
    for item in sent_results:
        star = STAR_LABEL_MAP.get(item["label"], 0)
        star_scores[star] = round(item["score"], 4)

    predicted_rating = max(star_scores, key=star_scores.get)
    weighted_rating = sum(s * sc for s, sc in star_scores.items())

    # Map to sentiment category
    if weighted_rating >= 3.5:
        sentiment_label = "Positive"
    elif weighted_rating <= 2.5:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    # Emotion
    emo_results = emotion_model(text[:512])[0]
    emotion_scores = {item["label"]: round(item["score"], 4) for item in emo_results}
    dominant_emotion = max(emotion_scores, key=emotion_scores.get)

    return {
        "text": text,
        "predicted_rating": predicted_rating,
        "weighted_rating": round(weighted_rating, 2),
        "sentiment_label": sentiment_label,
        "star_scores": star_scores,
        "dominant_emotion": dominant_emotion,
        "emotion_scores": emotion_scores,
    }


# ──────────────────────────────────────────────
# Batch Review Analysis
# ──────────────────────────────────────────────

def process_batch_reviews(df: pd.DataFrame, review_column: str, progress_bar=None) -> pd.DataFrame:
    """
    Process a DataFrame of reviews.
    Returns the original df with new analysis columns.
    """
    results = []
    total = len(df)
    for idx, row in df.iterrows():
        text = str(row[review_column])
        analysis = analyze_single_review(text)
        if analysis:
            results.append({
                "Review": analysis["text"],
                "Predicted Rating": analysis["predicted_rating"],
                "Weighted Rating": analysis["weighted_rating"],
                "Sentiment": analysis["sentiment_label"],
                "Dominant Emotion": analysis["dominant_emotion"],
                **{f"Emotion_{k}": v for k, v in analysis["emotion_scores"].items()},
                **{f"Star_{k}_Score": v for k, v in analysis["star_scores"].items()},
            })
        else:
            results.append({"Review": text, "Predicted Rating": 0,
                            "Weighted Rating": 0, "Sentiment": "Unknown",
                            "Dominant Emotion": "Unknown"})
        if progress_bar is not None:
            progress_bar.progress((idx + 1) / total, text=f"Analyzing review {idx + 1}/{total}")

    return pd.DataFrame(results)


def generate_recommendation(results_df: pd.DataFrame) -> dict:
    """
    Generate a purchase recommendation based on aggregated analysis.
    """
    avg_rating = results_df["Weighted Rating"].mean()
    sentiment_counts = results_df["Sentiment"].value_counts(normalize=True) * 100

    positive_pct = sentiment_counts.get("Positive", 0)
    negative_pct = sentiment_counts.get("Negative", 0)
    neutral_pct = sentiment_counts.get("Neutral", 0)

    # Dominant emotion across all reviews
    emotion_cols = [c for c in results_df.columns if c.startswith("Emotion_")]
    if emotion_cols:
        avg_emotions = results_df[emotion_cols].mean()
        dominant_emotion = avg_emotions.idxmax().replace("Emotion_", "")
    else:
        dominant_emotion = "neutral"

    # Decision logic
    if avg_rating >= 3.8 and positive_pct >= 55:
        verdict = "✅ Highly Recommended"
        explanation = (
            f"With an average rating of **{avg_rating:.1f}/5** and "
            f"**{positive_pct:.0f}%** positive reviews, this product is a great buy!"
        )
    elif avg_rating >= 3.0 and positive_pct >= 40:
        verdict = "🟡 Worth Considering"
        explanation = (
            f"Average rating of **{avg_rating:.1f}/5** with "
            f"**{positive_pct:.0f}%** positive reviews. "
            f"Some mixed feelings — consider your specific needs."
        )
    else:
        verdict = "❌ Not Recommended"
        explanation = (
            f"Average rating is **{avg_rating:.1f}/5** with "
            f"**{negative_pct:.0f}%** negative reviews. "
            f"Proceed with caution."
        )

    return {
        "verdict": verdict,
        "explanation": explanation,
        "avg_rating": round(avg_rating, 2),
        "positive_pct": round(positive_pct, 1),
        "negative_pct": round(negative_pct, 1),
        "neutral_pct": round(neutral_pct, 1),
        "dominant_emotion": dominant_emotion,
        "total_reviews": len(results_df),
    }


# ──────────────────────────────────────────────
# Keyword Extraction helpers
# ──────────────────────────────────────────────

POSITIVE_KEYWORDS = {
    "amazing", "love", "great", "excellent", "perfect", "fantastic", "wonderful",
    "best", "awesome", "outstanding", "incredible", "recommend", "happy",
    "beautiful", "superb", "brilliant", "exceptional", "impressed", "quality",
    "convenient", "durable", "comfortable", "reliable", "fast", "easy",
}

NEGATIVE_KEYWORDS = {
    "terrible", "horrible", "worst", "awful", "bad", "poor", "waste",
    "disappointed", "broken", "cheap", "flimsy", "garbage", "defective",
    "useless", "annoying", "frustrating", "slow", "damaged", "regret",
    "unhelpful", "rude", "overpriced", "scam", "fake", "refund",
}


def extract_keywords(text: str) -> dict:
    """Extract positive and negative keywords from text."""
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))
    return {
        "positive": words & POSITIVE_KEYWORDS,
        "negative": words & NEGATIVE_KEYWORDS,
    }
