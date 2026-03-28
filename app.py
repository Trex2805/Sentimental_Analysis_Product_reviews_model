"""
🎯 Sentiment & Emotion Analyzer — Streamlit Web App
====================================================
Analyze product reviews for sentiment (positive / negative / neutral),
detect emotions (joy, anger, sadness …), and predict star ratings.

Models used (Hugging Face):
  • nlptown/bert-base-multilingual-uncased-sentiment  → 1-5 star rating
  • j-hartmann/emotion-english-distilroberta-base     → 7 emotion classes
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io, base64, time

from utils import (
    analyze_single_review,
    process_batch_reviews,
    generate_recommendation,
    extract_keywords,
    load_sentiment_model,
    load_emotion_model,
    EMOTION_EMOJI,
    EMOTION_COLORS,
    SENTIMENT_COLORS,
)

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment & Emotion Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hero gradient header ── */
.hero-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2.5rem 2rem;
    border-radius: 1rem;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(102,126,234,0.35);
}
.hero-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-header p {
    font-size: 1.05rem;
    opacity: 0.9;
    margin: 0.5rem 0 0;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 1rem;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    transition: transform 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
}
.metric-card .value {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-card .label {
    font-size: 0.85rem;
    color: #a0aec0;
    margin-top: 0.25rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Verdict cards ── */
.verdict-card {
    border-radius: 1rem;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 4px 25px rgba(0,0,0,0.12);
}
.verdict-positive {
    background: linear-gradient(135deg, #0d7a3e 0%, #1abc5e 100%);
    color: white;
}
.verdict-neutral {
    background: linear-gradient(135deg, #c27803 0%, #f0ad4e 100%);
    color: white;
}
.verdict-negative {
    background: linear-gradient(135deg, #a01030 0%, #e74c3c 100%);
    color: white;
}

/* ── Keyword chips ── */
.keyword-pos {
    display: inline-block;
    background: #d4edda;
    color: #155724;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 3px;
    font-size: 0.85rem;
    font-weight: 500;
}
.keyword-neg {
    display: inline-block;
    background: #f8d7da;
    color: #721c24;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 3px;
    font-size: 0.85rem;
    font-weight: 500;
}

/* ── Section divider ── */
.section-title {
    font-size: 1.4rem;
    font-weight: 700;
    margin: 1.5rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 3px solid #667eea;
    display: inline-block;
}

/* ── Sidebar polish ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e0e0e0;
}

/* ── Hide Streamlit branding ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Hero Header
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>🎯 Sentiment & Emotion Analyzer</h1>
    <p>AI-powered product review analysis using Hugging Face Transformers</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Navigation")
    page = st.radio(
        "Choose a mode",
        ["📝 Single Review", "📂 Batch Analysis", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### 🤖 Models Used")
    st.markdown(
        "- **Rating**: `nlptown/bert-base-multilingual-uncased-sentiment`\n"
        "- **Emotion**: `j-hartmann/emotion-english-distilroberta-base`"
    )
    st.markdown("---")
    st.markdown(
        "<p style='color:#888;font-size:0.8rem;text-align:center;'>"
        "Built with ❤️ using Streamlit & HuggingFace</p>",
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helper: render star rating as HTML
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def star_html(rating: int) -> str:
    return "".join(["⭐" if i < rating else "☆" for i in range(5)])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Page: Single Review Analysis
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if page == "📝 Single Review":
    st.markdown('<div class="section-title">📝 Analyze a Single Review</div>', unsafe_allow_html=True)
    st.write("Enter a product review below and click **Analyze** to see sentiment, emotion, and predicted rating.")

    review_text = st.text_area(
        "Review Text",
        height=150,
        placeholder="e.g., 'This product is absolutely amazing! Best purchase I have ever made.'",
        key="single_review_input",
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)

    if analyze_btn and review_text.strip():
        with st.spinner("🤖 Loading models and analyzing…"):
            result = analyze_single_review(review_text)

        if result is None:
            st.error("Could not analyze the provided text. Please enter a valid review.")
        else:
            st.markdown("---")

            # ── Top metric cards ──
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value">{star_html(result['predicted_rating'])}</div>
                    <div class="label">Predicted Rating ({result['predicted_rating']}/5)</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                emoji = EMOTION_EMOJI.get(result['dominant_emotion'], "🔵")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value">{emoji}</div>
                    <div class="label">Emotion: {result['dominant_emotion'].title()}</div>
                </div>""", unsafe_allow_html=True)
            with c3:
                sent_color = SENTIMENT_COLORS.get(result['sentiment_label'], "#888")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value" style="background:none;-webkit-text-fill-color:{sent_color};color:{sent_color};">
                        {result['sentiment_label']}
                    </div>
                    <div class="label">Overall Sentiment</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Charts ──
            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("##### ⭐ Star Rating Distribution")
                star_data = pd.DataFrame({
                    "Stars": [f"{k} ⭐" for k in sorted(result["star_scores"])],
                    "Confidence": [result["star_scores"][k] for k in sorted(result["star_scores"])],
                })
                fig_stars = px.bar(
                    star_data, x="Stars", y="Confidence",
                    color="Confidence",
                    color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
                    text_auto=".1%",
                )
                fig_stars.update_layout(
                    showlegend=False,
                    coloraxis_showscale=False,
                    yaxis_tickformat=".0%",
                    height=350,
                    margin=dict(t=20, b=40),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_stars, use_container_width=True)

            with col_right:
                st.markdown("##### 🎭 Emotion Breakdown")
                emo_data = pd.DataFrame({
                    "Emotion": [f"{EMOTION_EMOJI.get(k, '')} {k.title()}" for k in result["emotion_scores"]],
                    "Score": list(result["emotion_scores"].values()),
                    "Color": [EMOTION_COLORS.get(k, "#888") for k in result["emotion_scores"]],
                })
                fig_emo = px.bar(
                    emo_data, x="Score", y="Emotion",
                    orientation="h",
                    color="Emotion",
                    color_discrete_sequence=[EMOTION_COLORS.get(k, "#888") for k in result["emotion_scores"]],
                    text_auto=".1%",
                )
                fig_emo.update_layout(
                    showlegend=False,
                    xaxis_tickformat=".0%",
                    height=350,
                    margin=dict(t=20, b=40),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_emo, use_container_width=True)

            # ── Keyword Highlights ──
            kw = extract_keywords(review_text)
            if kw["positive"] or kw["negative"]:
                st.markdown("##### 🔑 Keyword Highlights")
                kw_html = ""
                for w in kw["positive"]:
                    kw_html += f'<span class="keyword-pos">✅ {w}</span> '
                for w in kw["negative"]:
                    kw_html += f'<span class="keyword-neg">❌ {w}</span> '
                st.markdown(kw_html, unsafe_allow_html=True)

    elif analyze_btn:
        st.warning("Please enter a review to analyze.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Page: Batch Analysis
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "📂 Batch Analysis":
    st.markdown('<div class="section-title">📂 Batch Review Analysis</div>', unsafe_allow_html=True)
    st.write(
        "Upload a **CSV** or **XLSX** file containing product reviews. "
        "Select the column that holds review text, then hit **Analyze All**."
    )

    uploaded = st.file_uploader(
        "Upload your file", type=["csv", "xlsx"],
        help="Accepted formats: .csv, .xlsx",
    )

    if uploaded is not None:
        try:
            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Error reading file: {e}")
            st.stop()

        st.success(f"✅ Loaded **{len(df)}** rows × **{len(df.columns)}** columns")
        with st.expander("🔎 Preview uploaded data", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)

        text_columns = [c for c in df.columns if df[c].dtype == "object"]
        if not text_columns:
            st.error("No text columns found in the uploaded file.")
            st.stop()

        review_col = st.selectbox("Select the column containing reviews", text_columns)

        col_go, _ = st.columns([1, 4])
        with col_go:
            go_btn = st.button("🚀 Analyze All", type="primary", use_container_width=True)

        if go_btn:
            progress = st.progress(0, text="Starting analysis…")
            results_df = process_batch_reviews(df, review_col, progress_bar=progress)
            progress.empty()

            st.session_state["batch_results"] = results_df

    # ── Show results if available ──
    if "batch_results" in st.session_state:
        results_df = st.session_state["batch_results"]
        rec = generate_recommendation(results_df)

        st.markdown("---")

        # ── Recommendation Verdict ──
        if "Highly Recommended" in rec["verdict"]:
            v_class = "verdict-positive"
        elif "Not Recommended" in rec["verdict"]:
            v_class = "verdict-negative"
        else:
            v_class = "verdict-neutral"

        st.markdown(f"""
        <div class="verdict-card {v_class}">
            <h2 style="margin:0;">{rec['verdict']}</h2>
            <p style="font-size:1.1rem;margin:0.5rem 0 0;">{rec['explanation']}</p>
        </div>
        """, unsafe_allow_html=True)

        # ── Summary metric cards ──
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{rec['total_reviews']}</div>
                <div class="label">Total Reviews</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{rec['avg_rating']}/5</div>
                <div class="label">Avg Rating</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{rec['positive_pct']}%</div>
                <div class="label">Positive</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            emoji = EMOTION_EMOJI.get(rec['dominant_emotion'], "🔵")
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{emoji}</div>
                <div class="label">{rec['dominant_emotion'].title()} (Dominant)</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Dashboard Charts ──
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Sentiment", "🎭 Emotions", "⭐ Ratings", "☁️ Word Cloud"
        ])

        # ── Tab 1: Sentiment ──
        with tab1:
            col_pie, col_bar = st.columns(2)
            sent_counts = results_df["Sentiment"].value_counts()

            with col_pie:
                fig_pie = px.pie(
                    values=sent_counts.values,
                    names=sent_counts.index,
                    color=sent_counts.index,
                    color_discrete_map=SENTIMENT_COLORS,
                    title="Sentiment Distribution",
                    hole=0.45,
                )
                fig_pie.update_traces(textinfo="percent+label", textfont_size=14)
                fig_pie.update_layout(
                    height=400,
                    margin=dict(t=50, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_bar:
                fig_bar = px.bar(
                    x=sent_counts.index, y=sent_counts.values,
                    color=sent_counts.index,
                    color_discrete_map=SENTIMENT_COLORS,
                    title="Sentiment Counts",
                    labels={"x": "Sentiment", "y": "Count"},
                    text_auto=True,
                )
                fig_bar.update_layout(
                    showlegend=False,
                    height=400,
                    margin=dict(t=50, b=20),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # ── Trend chart (review index as proxy for time) ──
            st.markdown("##### 📈 Sentiment Trend Across Reviews")
            trend_df = results_df.copy()
            trend_df["Review #"] = range(1, len(trend_df) + 1)
            fig_trend = px.line(
                trend_df, x="Review #", y="Weighted Rating",
                markers=True,
                color_discrete_sequence=["#667eea"],
                title="Weighted Rating per Review",
            )
            fig_trend.add_hline(y=3, line_dash="dash", line_color="#f39c12",
                                annotation_text="Neutral threshold")
            fig_trend.update_layout(
                height=350,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        # ── Tab 2: Emotions ──
        with tab2:
            emo_counts = results_df["Dominant Emotion"].value_counts()
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                fig_emo_pie = px.pie(
                    values=emo_counts.values,
                    names=emo_counts.index,
                    color=emo_counts.index,
                    color_discrete_map=EMOTION_COLORS,
                    title="Dominant Emotion Distribution",
                    hole=0.45,
                )
                fig_emo_pie.update_traces(textinfo="percent+label", textfont_size=13)
                fig_emo_pie.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_emo_pie, use_container_width=True)

            with col_e2:
                # Average emotion scores radar
                emo_cols = [c for c in results_df.columns if c.startswith("Emotion_")]
                if emo_cols:
                    avg_emo = results_df[emo_cols].mean()
                    categories = [c.replace("Emotion_", "").title() for c in avg_emo.index]
                    values = avg_emo.values.tolist()
                    values.append(values[0])  # close the polygon
                    categories.append(categories[0])

                    fig_radar = go.Figure(go.Scatterpolar(
                        r=values, theta=categories, fill="toself",
                        line_color="#667eea", fillcolor="rgba(102,126,234,0.25)",
                    ))
                    fig_radar.update_layout(
                        title="Average Emotion Scores (Radar)",
                        polar=dict(radialaxis=dict(visible=True, range=[0, max(values) * 1.2])),
                        height=400,
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

        # ── Tab 3: Ratings ──
        with tab3:
            rating_counts = results_df["Predicted Rating"].value_counts().sort_index()
            fig_rating = px.bar(
                x=[f"{k} ⭐" for k in rating_counts.index],
                y=rating_counts.values,
                color=rating_counts.values,
                color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
                title="Predicted Rating Distribution",
                labels={"x": "Rating", "y": "Count"},
                text_auto=True,
            )
            fig_rating.update_layout(
                coloraxis_showscale=False,
                showlegend=False,
                height=400,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_rating, use_container_width=True)

            # Histogram of weighted ratings
            fig_hist = px.histogram(
                results_df, x="Weighted Rating", nbins=20,
                color_discrete_sequence=["#764ba2"],
                title="Weighted Rating Distribution",
                marginal="box",
            )
            fig_hist.update_layout(
                height=350,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # ── Tab 4: Word Cloud ──
        with tab4:
            all_text = " ".join(results_df["Review"].astype(str).tolist())
            if all_text.strip():
                wc = WordCloud(
                    width=1000, height=500,
                    background_color=None,
                    mode="RGBA",
                    colormap="cool",
                    max_words=120,
                    contour_width=0,
                    margin=10,
                ).generate(all_text)

                fig_wc, ax = plt.subplots(figsize=(12, 6))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                fig_wc.patch.set_alpha(0)
                st.pyplot(fig_wc, use_container_width=True)
            else:
                st.info("No text to generate a word cloud.")

        # ── Detailed Results Table ──
        st.markdown("---")
        st.markdown('<div class="section-title">📋 Detailed Results</div>', unsafe_allow_html=True)

        display_cols = ["Review", "Predicted Rating", "Weighted Rating", "Sentiment", "Dominant Emotion"]
        st.dataframe(
            results_df[display_cols].style.applymap(
                lambda v: f"color: {SENTIMENT_COLORS.get(v, '')}" if v in SENTIMENT_COLORS else "",
                subset=["Sentiment"],
            ),
            use_container_width=True,
            height=400,
        )

        # ── Export to CSV ──
        csv_data = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "💾 Export Results to CSV",
            data=csv_data,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv",
            type="primary",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Page: About
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "ℹ️ About":
    st.markdown('<div class="section-title">ℹ️ About This App</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🎯 Sentiment & Emotion Analyzer

    This application uses **state-of-the-art NLP models** from Hugging Face to analyze
    product reviews and provide actionable insights.

    ---

    #### ✨ Features

    | Feature | Description |
    |---|---|
    | **Single Review Analysis** | Enter any product review to get instant sentiment, emotion, and star-rating predictions |
    | **Batch File Upload** | Upload CSV/XLSX files with hundreds of reviews for bulk analysis |
    | **Interactive Dashboards** | Pie charts, bar graphs, radar plots, trend lines, and histograms |
    | **Word Cloud** | Visual representation of the most frequent terms |
    | **Keyword Highlighting** | Identifies positive and negative keywords in reviews |
    | **Purchase Recommendation** | AI-powered verdict on whether a product is worth buying |
    | **CSV Export** | Download detailed analysis results |

    ---

    #### 🤖 Models

    1. **Star Rating Prediction**
       - Model: `nlptown/bert-base-multilingual-uncased-sentiment`
       - Predicts 1–5 star ratings with confidence scores
       - Supports multiple languages

    2. **Emotion Detection**
       - Model: `j-hartmann/emotion-english-distilroberta-base`
       - Detects 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise
       - Based on DistilRoBERTa architecture

    ---

    #### 📁 File Format

    Your CSV / XLSX file should have at least one text column containing reviews.
    A sample file (`sample_reviews.csv`) is included in the project.

    **Example format:**

    | review |
    |---|
    | This product is amazing! |
    | Terrible quality, very disappointed. |
    | It's okay, nothing special. |

    ---

    #### 🚀 Deployment

    This app can be deployed on:
    - **Streamlit Cloud** — push to GitHub, connect repo on [share.streamlit.io](https://share.streamlit.io)
    - **Hugging Face Spaces** — create a Space with Streamlit SDK
    - **Local** — `streamlit run app.py`

    ---

    #### 🛠️ Tech Stack

    - Python 3.9+
    - Streamlit
    - Hugging Face Transformers (PyTorch)
    - Plotly, Matplotlib, Seaborn
    - WordCloud
    - Pandas

    ---

    <p style="text-align:center;color:#888;font-size:0.85rem;">
        Made with ❤️ — Sentiment & Emotion Analyzer v1.0
    </p>
    """, unsafe_allow_html=True)
