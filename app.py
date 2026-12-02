"""Streamlit entry point for MyTravelHelper (run: streamlit run app.py)."""

from __future__ import annotations

import html
import streamlit as st

from backend.analyzer import (
    AVAILABLE_MODELS,
    FAST_MODEL_ID,
    SMART_MODEL_ID,
    analyze_request,
    analyze_text,
)

st.set_page_config(
    page_title="MyTravelHelper · Smart Travel NLP",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENT_STYLES: dict[str, dict[str, str]] = {
    "Positive": {"bg": "rgba(16, 185, 129, 0.14)", "fg": "#10b981", "border": "rgba(16, 185, 129, 0.35)", "icon": "👍"},
    "Negative": {"bg": "rgba(239, 68, 68, 0.14)", "fg": "#ef4444", "border": "rgba(239, 68, 68, 0.35)", "icon": "👎"},
    "Neutral": {"bg": "rgba(59, 130, 246, 0.14)", "fg": "#3b82f6", "border": "rgba(59, 130, 246, 0.35)", "icon": "😐"},
    "Mixed": {"bg": "rgba(245, 158, 11, 0.15)", "fg": "#f59e0b", "border": "rgba(245, 158, 11, 0.38)", "icon": "⚖️"},
}

ASPECT_ICONS: dict[str, str] = {
    "Room": "🛏️",
    "Service": "🛎️",
    "Food": "🍽️",
    "Price": "💰",
    "Location": "📍",
    "Amenities": "✨",
}

ENTITY_ICONS: dict[str, str] = {
    "Place": "📍",
    "Date": "📅",
    "Budget": "💵",
    "Duration": "⏱️",
    "Party size": "👥",
}

SAMPLE_REVIEWS: dict[str, str] = {
    "Mixed (Room / Food / Price / Staff)": "The room was clean, but the food was expensive and the staff were friendly.",
    "Positive Luxury Stay": "The ocean view was breathtaking and the breakfast buffet was delicious. Our room was spotless and the concierge was super helpful.",
    "Negative Budget Hotel": "The location was noisy, the Wi-Fi barely worked, and the price was way too high for such a tiny bathroom.",
}

SAMPLE_REQUESTS: dict[str, str] = {
    "Kyoto 3-Day Trip": "Plan a 3-day trip to Kyoto in April for 2 people, under $800.",
    "Da Nang Beach Stay": "Recommend an affordable beach hotel in Da Nang from July 12 to July 15 for 4 adults.",
    "Tokyo Airport Transfer": "How to get from Narita Airport to Tokyo downtown by train?",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        padding: 1.75rem 2rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(2, 132, 199, 0.18);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: rgba(255, 255, 255, 0.88);
        margin: 0 0 0.9rem 0;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #f8fafc;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .glass-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(148, 163, 184, 0.06);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .aspect-card {
        border: 1px solid rgba(148, 163, 184, 0.24);
        background: rgba(148, 163, 184, 0.05);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        height: 100%;
    }
    .aspect-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.55rem;
    }
    .aspect-title {
        font-size: 1.05rem;
        font-weight: 600;
    }
    .sentiment-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .evidence-quote {
        font-size: 0.9rem;
        opacity: 0.88;
        font-style: italic;
        margin-top: 0.45rem;
        padding-left: 0.65rem;
        border-left: 3px solid rgba(148, 163, 184, 0.45);
    }
    .topic-pill {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        margin: 0.2rem 0.35rem 0.2rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
        background: rgba(14, 165, 233, 0.12);
        color: #0284c7;
        border: 1px solid rgba(14, 165, 233, 0.3);
    }
    .bar-track {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        display: flex;
        background: rgba(148, 163, 184, 0.2);
        margin: 0.5rem 0 0.35rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _sentiment_badge(label: str) -> str:
    style = SENTIMENT_STYLES.get(label, SENTIMENT_STYLES["Neutral"])
    safe_label = html.escape(label)
    return (
        f'<span class="sentiment-pill" '
        f'style="background:{style["bg"]};color:{style["fg"]};border:1px solid {style["border"]};">'
        f'{style["icon"]} {safe_label}</span>'
    )


if "history" not in st.session_state:
    st.session_state["history"] = []
if "review_text" not in st.session_state:
    st.session_state["review_text"] = ""
if "request_text" not in st.session_state:
    st.session_state["request_text"] = ""

with st.sidebar:
    st.header("⚙️ Model & Settings")
    model_options = list(AVAILABLE_MODELS.keys())
    selected_model = st.selectbox(
        "Sentiment model",
        options=model_options,
        index=0,
        format_func=lambda mid: AVAILABLE_MODELS[mid]["name"],
    )
    st.caption(AVAILABLE_MODELS[selected_model]["description"])
    if selected_model == SMART_MODEL_ID:
        st.caption(
            f"If offline and not yet cached, it automatically falls back to `{FAST_MODEL_ID.split('/')[-1]}`."
        )

    st.divider()
    st.subheader("🧠 How Smart ABSA Works")
    st.markdown(
        """
        1. **Clause Segmentation**: Splits compound reviews on punctuation and contrast words (`but`, `however`, `although`, independent `and`).
        2. **Aspect Matching**: Maps each clause to Room, Service, Food, Price, Location, or Amenities.
        3. **Targeted Scoring**: Scores each clause independently so positive clauses don't mask negative ones.
        """
    )

    if st.session_state["history"]:
        st.divider()
        st.subheader("🕘 Recent Analyses")
        for item in reversed(st.session_state["history"][-5:]):
            st.markdown(f"**{item['type']}** · {item['badge']}")
            st.caption(item["preview"])

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🧭 MyTravelHelper</div>
        <div class="hero-subtitle">Clause-aware Aspect-Based Sentiment Analysis &amp; Travel Request Understanding</div>
        <div class="hero-badges">
            <span class="hero-badge">⚡ Local CPU Inference</span>
            <span class="hero-badge">🔍 Clause-Level ABSA</span>
            <span class="hero-badge">🏷️ Intent &amp; Entity Extraction</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

review_tab, request_tab = st.tabs(["📝 Review Analysis", "🧳 Travel Request"])

with review_tab:
    st.markdown("#### Quick sample reviews")
    preset_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (label, sample_text) in zip(preset_cols, SAMPLE_REVIEWS.items()):
        if col.button(label, use_container_width=True, key=f"preset_rev_{label}"):
            st.session_state["review_text"] = sample_text

    review = st.text_area(
        "Paste an English hotel or travel review",
        placeholder="The room was clean, but the food was expensive and the staff were friendly.",
        height=130,
        max_chars=5000,
        key="review_text",
    )

    analyze_clicked = st.button("✨ Analyze Review", type="primary", key="analyze_review")
    if analyze_clicked:
        if not review.strip():
            st.warning("Enter a review before analyzing.")
        else:
            try:
                with st.spinner("Running clause-level sentiment analysis…"):
                    result = analyze_text(review, model_id=selected_model)

                overall = result["overall"]
                breakdown = result["breakdown"]
                total_clauses = max(1, sum(breakdown.values()))

                if result["model_id"] != selected_model:
                    st.info(
                        f"Selected model wasn't cached offline; automatically used `{result['model_id']}`."
                    )

                st.session_state["history"].append(
                    {
                        "type": "Review",
                        "badge": overall["label"],
                        "preview": (review[:60] + "…") if len(review) > 60 else review,
                    }
                )

                # Summary metrics row
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Overall Sentiment</div>'
                        f'<div style="margin-top:0.35rem;">{_sentiment_badge(overall["label"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Model Confidence</div>'
                        f'<div style="font-size:1.35rem;font-weight:700;margin-top:0.15rem;">{overall["confidence"]:.1%}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m3:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Clauses Analyzed</div>'
                        f'<div style="font-size:1.35rem;font-weight:700;margin-top:0.15rem;">{len(result["clauses"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m4:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Aspects Detected</div>'
                        f'<div style="font-size:1.35rem;font-weight:700;margin-top:0.15rem;">{len(result["aspects"])}</div></div>',
                        unsafe_allow_html=True,
                    )

                # Clause sentiment distribution bar
                pos_pct = (breakdown["Positive"] / total_clauses) * 100
                neu_pct = (breakdown["Neutral"] / total_clauses) * 100
                neg_pct = (breakdown["Negative"] / total_clauses) * 100
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <div style="display:flex;justify-content:space-between;font-size:0.85rem;font-weight:600;">
                            <span>Clause Sentiment Distribution</span>
                            <span>👍 {breakdown['Positive']} · 😐 {breakdown['Neutral']} · 👎 {breakdown['Negative']}</span>
                        </div>
                        <div class="bar-track">
                            <div style="width:{pos_pct:.1f}%;background:#10b981;"></div>
                            <div style="width:{neu_pct:.1f}%;background:#3b82f6;"></div>
                            <div style="width:{neg_pct:.1f}%;background:#ef4444;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Aspect-based sentiment cards
                st.markdown("#### 🎯 Aspect-Based Sentiment")
                if result["aspects"]:
                    cols = st.columns(2)
                    for idx, row in enumerate(result["aspects"]):
                        icon = ASPECT_ICONS.get(row["aspect"], "🔹")
                        badge = _sentiment_badge(row["label"])
                        safe_aspect = html.escape(row["aspect"])
                        safe_evidence = html.escape(row["evidence"])
                        conf_pct = int(round(row["confidence"] * 100))
                        bar_color = SENTIMENT_STYLES.get(row["label"], SENTIMENT_STYLES["Neutral"])["fg"]
                        with cols[idx % 2]:
                            st.markdown(
                                f"""
                                <div class="aspect-card">
                                    <div class="aspect-header">
                                        <span class="aspect-title">{icon} {safe_aspect}</span>
                                        {badge}
                                    </div>
                                    <div style="font-size:0.8rem;opacity:0.75;">Confidence: <strong>{row['confidence']:.1%}</strong></div>
                                    <div style="width:100%;height:6px;background:rgba(148,163,184,0.2);border-radius:999px;margin:0.35rem 0 0.5rem 0;overflow:hidden;">
                                        <div style="width:{conf_pct}%;height:100%;background:{bar_color};"></div>
                                    </div>
                                    <div class="evidence-quote">“{safe_evidence}”</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("No configured aspects (Room, Service, Food, Price, Location, Amenities) were detected.")

                # Clause-by-clause expander
                with st.expander("🔎 Clause-by-clause breakdown"):
                    st.dataframe(
                        [
                            {
                                "Clause": item["clause"],
                                "Sentiment": item["label"],
                                "Confidence": f"{item['confidence']:.1%}",
                            }
                            for item in result["clauses"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                # Topics
                st.markdown("#### 🏷️ Detected Travel Topics")
                if result["topics"]:
                    pills = "".join(f'<span class="topic-pill">{html.escape(t)}</span>' for t in result["topics"])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.write("No configured travel topic was detected.")

                st.caption(f"Active model: `{result['model_id']}` · CPU inference")

            except (ValueError, TypeError) as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error("Could not load or run the model. Check installed requirements or local cache.")
                st.exception(exc)

with request_tab:
    st.markdown("#### Quick sample requests")
    req_cols = st.columns(len(SAMPLE_REQUESTS))
    for col, (label, sample_req) in zip(req_cols, SAMPLE_REQUESTS.items()):
        if col.button(label, use_container_width=True, key=f"preset_req_{label}"):
            st.session_state["request_text"] = sample_req

    request = st.text_area(
        "Describe what you need for your trip",
        placeholder="Plan a 3-day trip to Kyoto in April for 2 people, under $800.",
        height=120,
        max_chars=5000,
        key="request_text",
    )

    if st.button("🧭 Analyze Request", type="primary", key="analyze_request"):
        if not request.strip():
            st.warning("Enter a travel request first.")
        else:
            try:
                result = analyze_request(request)
                st.session_state["history"].append(
                    {
                        "type": "Request",
                        "badge": result["intent"],
                        "preview": (request[:60] + "…") if len(request) > 60 else request,
                    }
                )

                r1, r2 = st.columns([2, 1])
                with r1:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Detected Intent</div>'
                        f'<div style="font-size:1.35rem;font-weight:700;margin-top:0.2rem;">🎯 {html.escape(result["intent"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                with r2:
                    st.markdown(
                        f'<div class="glass-card"><div style="font-size:0.82rem;opacity:0.75;">Rule-Match Score</div>'
                        f'<div style="font-size:1.35rem;font-weight:700;margin-top:0.2rem;">{result["confidence"]:.0%}</div></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("#### 📦 Extracted Entities")
                if result["entities"]:
                    ent_cols = st.columns(min(3, len(result["entities"])))
                    for idx, item in enumerate(result["entities"]):
                        icon = ENTITY_ICONS.get(item["type"], "🏷️")
                        with ent_cols[idx % len(ent_cols)]:
                            st.markdown(
                                f'<div class="glass-card"><div style="font-size:0.78rem;opacity:0.72;">{icon} {html.escape(item["type"])}</div>'
                                f'<div style="font-size:1.08rem;font-weight:600;margin-top:0.2rem;">{html.escape(item["value"])}</div></div>',
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("No date, budget, duration, party size, or place pattern was detected.")

                st.markdown("#### 🏷️ Related Travel Topics")
                if result["topics"]:
                    pills = "".join(f'<span class="topic-pill">{html.escape(t)}</span>' for t in result["topics"])
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.write("No configured topic detected.")

            except (ValueError, TypeError) as exc:
                st.warning(str(exc))

with st.expander("ℹ️ Model & Architecture Notes"):
    st.markdown(
        """
        - **Smart 3-Class Model (`cardiffnlp/twitter-roberta-base-sentiment-latest`)**: Distinguishes Positive, Neutral, and Negative sentiment on real-world text.
        - **Fast Fallback (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`)**: 67M-parameter local CPU model used automatically if offline or selected in the sidebar.
        - **Clause-Level ABSA**: Splits compound sentences into independent clauses before scoring each aspect, preventing positive clauses from overriding negative ones (e.g., *“The room was clean, but the food was expensive”*).
        - **Privacy**: All inference runs locally; no review text is sent to an external API.
        """
    )
