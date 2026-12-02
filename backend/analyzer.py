"""Local, CPU-friendly travel text analysis with Hugging Face Transformers."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

FAST_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SMART_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_ID = SMART_MODEL_ID
MAX_CHARS = 5000

AVAILABLE_MODELS: dict[str, dict[str, str]] = {
    SMART_MODEL_ID: {
        "name": "RoBERTa 3-Class Sentiment (Smart)",
        "description": "Positive / Neutral / Negative classification tuned on diverse real-world text.",
    },
    FAST_MODEL_ID: {
        "name": "DistilBERT SST-2 (Fast & Lightweight)",
        "description": "Compact 67M-parameter binary Positive / Negative model, ultra-fast on CPU.",
    },
}

ASPECTS: dict[str, tuple[str, ...]] = {
    "Room": (
        "room", "rooms", "bed", "beds", "mattress", "pillow", "cleanliness",
        "bathroom", "shower", "suite", "balcony", "housekeeping", "ac",
        "air conditioning", "noisy", "quiet", "spacious",
    ),
    "Service": (
        "staff", "service", "reception", "front desk", "concierge", "host",
        "guide", "waiter", "waitress", "manager", "check-in", "checkin",
        "check-out", "checkout", "hospitality",
    ),
    "Food": (
        "food", "breakfast", "lunch", "dinner", "restaurant", "meal", "meals",
        "buffet", "coffee", "drinks", "menu", "cuisine", "cafe", "café", "dining",
    ),
    "Price": (
        "price", "prices", "pricing", "expensive", "overpriced", "pricey",
        "cheap", "affordable", "inexpensive", "value", "cost", "costs",
        "fee", "fees", "worth", "rate", "rates", "budget",
    ),
    "Location": (
        "location", "view", "views", "beach", "airport", "center", "centre",
        "downtown", "station", "metro", "subway", "neighborhood", "neighbourhood",
        "walkable", "distance",
    ),
    "Amenities": (
        "wifi", "wi-fi", "internet", "pool", "gym", "fitness", "spa",
        "parking", "elevator", "lift", "lobby", "lounge",
    ),
}

TOPICS: dict[str, tuple[str, ...]] = {
    "Accommodation": ("hotel", "hostel", "resort", "room", "bed", "stay", "apartment", "suite"),
    "Food": ("food", "breakfast", "lunch", "dinner", "restaurant", "meal", "cafe", "café", "buffet"),
    "Transport": ("flight", "airport", "train", "bus", "taxi", "transport", "transfer", "metro", "subway"),
    "Activities": ("tour", "museum", "hike", "beach", "activity", "activities", "sightseeing"),
    "Service": ("staff", "service", "guide", "reception", "host", "concierge"),
    "Price": ("price", "expensive", "overpriced", "cheap", "affordable", "value", "cost", "budget"),
    "Location": ("location", "view", "neighborhood", "neighbourhood", "center", "centre", "downtown"),
    "Amenities": ("wifi", "wi-fi", "pool", "gym", "spa", "parking"),
}

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Find accommodation": ("hotel", "hostel", "resort", "stay", "room", "accommodation", "booking", "apartment"),
    "Plan an itinerary": ("itinerary", "plan", "schedule", "days in", "day trip", "route", "trip to"),
    "Get recommendations": ("recommend", "suggest", "where should", "best place", "what to do", "must-see", "tips"),
    "Find transport": ("flight", "train", "bus", "taxi", "transport", "airport transfer", "how to get"),
    "Set a budget": ("budget", "under $", "under €", "under £", "cheap", "affordable", "cost", "price"),
    "Find activities": ("activity", "activities", "tour", "museum", "hike", "beach", "sightseeing"),
}

PLACE_STOPWORDS = {
    "the", "a", "an", "my", "your", "our", "their", "hotel", "hostel", "restaurant",
    "airport", "beach", "museum", "city", "town", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october", "november", "december",
}

_CLAUSE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|felt|feels|seemed|seems|"
    r"looked|looks|tasted|tastes|smelled|smells|worked|works|got|gets|loved|love|"
    r"liked|like|hated|hate|enjoyed|enjoy|found|find|stayed|stay)\b",
    flags=re.IGNORECASE,
)

_CONTRAST_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:but|however|although|though|yet|whereas|while)\s+",
    flags=re.IGNORECASE,
)

_CONJUNCTION_SPLIT_RE = re.compile(r",\s+and\s+|\s+and\s+|,\s+", flags=re.IGNORECASE)


@lru_cache(maxsize=4)
def _load_pipeline(model_id: str) -> Any:
    """Load a Transformers sentiment pipeline on CPU and cache it."""
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=model_id,
        device=-1,  # CPU only; no CUDA dependency.
    )


def _sentiment_pipeline(model_id: str = MODEL_ID) -> tuple[Any, str]:
    """Load the requested model, falling back to the cached fast model if offline."""
    try:
        return _load_pipeline(model_id), model_id
    except Exception:
        if model_id != FAST_MODEL_ID:
            return _load_pipeline(FAST_MODEL_ID), FAST_MODEL_ID
        raise


def _validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Input must be text.")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please enter some travel text first.")
    if len(cleaned) > MAX_CHARS:
        raise ValueError(f"Please keep the text under {MAX_CHARS:,} characters.")
    return cleaned


def _normalize_label(raw_label: str, score: float) -> str:
    upper = raw_label.strip().upper()
    if upper in {"POSITIVE", "POS", "LABEL_2", "5 STARS", "4 STARS"}:
        return "Positive"
    if upper in {"NEGATIVE", "NEG", "LABEL_0", "1 STAR", "2 STARS"}:
        return "Negative"
    if upper in {"NEUTRAL", "NEU", "LABEL_1", "3 STARS"}:
        return "Neutral"
    return "Neutral" if score < 0.6 else "Positive"


def _sentiment(text: str, model_id: str = MODEL_ID) -> tuple[dict[str, Any], str]:
    pipe, active_model = _sentiment_pipeline(model_id)
    result = pipe(text, truncation=True, max_length=256)[0]
    score = float(result["score"])
    label = _normalize_label(str(result["label"]), score)
    # Binary SST-2 has no Neutral class; treat low-confidence predictions as Neutral.
    if active_model == FAST_MODEL_ID and score < 0.65:
        label = "Neutral"
    return {"label": label, "confidence": score}, active_model


def split_clauses(text: str) -> list[str]:
    """Split a review into sentiment-bearing clauses without breaking phrases like 'clean and spacious'."""
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?;])\s+|\n+", text)
        if part.strip()
    ]
    clauses: list[str] = []
    for sentence in sentences:
        contrast_parts = [p.strip() for p in _CONTRAST_SPLIT_RE.split(sentence) if p.strip()]
        for part in contrast_parts:
            subparts = _split_independent_conjunctions(part)
            clauses.extend(subparts)
    return clauses or [text.strip()]


def _split_independent_conjunctions(part: str) -> list[str]:
    """Split on ', ' or ' and ' only when both sides look like independent clauses."""
    matches = list(_CONJUNCTION_SPLIT_RE.finditer(part))
    if not matches:
        return [part]

    segments: list[str] = []
    start = 0
    for match in matches:
        left = part[start : match.start()].strip()
        right = part[match.end() :].strip()
        if _is_clause(left) and _is_clause(right):
            segments.append(left)
            start = match.end()
    tail = part[start:].strip()
    if tail:
        segments.append(tail)
    return segments or [part]


def _is_clause(fragment: str) -> bool:
    words = fragment.split()
    return len(words) >= 3 and bool(_CLAUSE_VERB_RE.search(fragment))


def _aspect_matches_clause(clause: str, keywords: tuple[str, ...]) -> bool:
    return any(
        re.search(rf"\b{re.escape(word)}\b", clause, flags=re.IGNORECASE)
        for word in keywords
    )


def _aggregate_aspect_sentiment(
    hits: list[str], model_id: str
) -> tuple[dict[str, Any], str]:
    """Score each matching clause independently and aggregate for the aspect."""
    if len(hits) == 1:
        sent, active_model = _sentiment(hits[0], model_id=model_id)
        return {**sent, "evidence": hits[0]}, active_model

    scored: list[dict[str, Any]] = []
    active_model = model_id
    for hit in hits:
        sent, active_model = _sentiment(hit, model_id=model_id)
        scored.append(sent)

    pos_scores = [s["confidence"] for s in scored if s["label"] == "Positive"]
    neg_scores = [s["confidence"] for s in scored if s["label"] == "Negative"]
    neu_scores = [s["confidence"] for s in scored if s["label"] == "Neutral"]

    if pos_scores and neg_scores:
        total_pos = sum(pos_scores)
        total_neg = sum(neg_scores)
        if abs(total_pos - total_neg) < 0.25:
            label = "Mixed"
            confidence = max(total_pos, total_neg) / len(scored)
        elif total_pos > total_neg:
            label = "Positive"
            confidence = total_pos / len(pos_scores)
        else:
            label = "Negative"
            confidence = total_neg / len(neg_scores)
    elif neg_scores:
        label = "Negative"
        confidence = sum(neg_scores) / len(neg_scores)
    elif pos_scores:
        label = "Positive"
        confidence = sum(pos_scores) / len(pos_scores)
    else:
        label = "Neutral"
        confidence = sum(neu_scores) / max(1, len(neu_scores))

    return {"label": label, "confidence": float(confidence), "evidence": " · ".join(hits)}, active_model


def analyze_text(text: str, model_id: str = MODEL_ID) -> dict[str, Any]:
    """Return overall sentiment, clause-level aspect sentiment, and travel topics."""
    cleaned = _validate_text(text)
    overall, active_model = _sentiment(cleaned, model_id=model_id)
    clauses = split_clauses(cleaned)

    clause_results: list[dict[str, Any]] = []
    for clause in clauses:
        c_sent, _ = _sentiment(clause, model_id=active_model)
        clause_results.append({"clause": clause, **c_sent})

    aspects: list[dict[str, Any]] = []
    for aspect, keywords in ASPECTS.items():
        hits = [clause for clause in clauses if _aspect_matches_clause(clause, keywords)]
        if hits:
            aspect_sent, _ = _aggregate_aspect_sentiment(hits, model_id=active_model)
            aspects.append({"aspect": aspect, **aspect_sent})

    breakdown = {
        "Positive": sum(1 for c in clause_results if c["label"] == "Positive"),
        "Neutral": sum(1 for c in clause_results if c["label"] == "Neutral"),
        "Negative": sum(1 for c in clause_results if c["label"] == "Negative"),
    }

    # If the review has both clearly positive and clearly negative clauses, mark overall as Mixed.
    if breakdown["Positive"] > 0 and breakdown["Negative"] > 0 and len(clauses) >= 2:
        overall = {
            "label": "Mixed",
            "confidence": overall["confidence"],
        }

    topics = detect_topics(cleaned)
    return {
        "text": cleaned,
        "model_id": active_model,
        "overall": overall,
        "aspects": aspects,
        "clauses": clause_results,
        "breakdown": breakdown,
        "topics": topics,
    }


def detect_topics(text: str) -> list[str]:
    """Return travel-review topics using a transparent multi-label keyword baseline."""
    lowered = text.lower()
    return [
        topic
        for topic, keywords in TOPICS.items()
        if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in keywords)
    ]


def classify_intent(text: str) -> dict[str, Any]:
    """Classify a travel-planning request with a small explainable keyword baseline."""
    cleaned = _validate_text(text)
    lowered = cleaned.lower()
    scores = {
        intent: sum(
            1
            for keyword in keywords
            if (
                re.search(rf"\b{re.escape(keyword)}\b", lowered)
                if keyword.replace(" ", "").isalnum()
                else keyword in lowered
            )
        )
        for intent, keywords in INTENT_KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = "General travel question"
    confidence = scores[best] / max(1, sum(scores.values()))
    return {
        "text": cleaned,
        "intent": best,
        "confidence": confidence,
        "scores": scores,
        "topics": detect_topics(cleaned),
    }


def extract_entities(text: str) -> list[dict[str, str]]:
    """Extract common planning entities using regex and a place-name heuristic."""
    cleaned = _validate_text(text)
    found: list[dict[str, str]] = []

    patterns = [
        (
            "Date",
            r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{1,2}(?:,\s*\d{4})?)?)\b",
        ),
        (
            "Budget",
            r"(?:\b(?:USD|EUR|GBP|VND)\s?\d[\d,.]*|[$€£]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:dollars?|euros?|pounds?|VND|USD|EUR|GBP)\b)",
        ),
        ("Duration", r"\b\d+\s?(?:-\s?)?(?:days?|nights?|weeks?)\b"),
        ("Party size", r"\b\d+\s?(?:people|persons?|adults?|travelers?|travellers?|guests?)\b"),
    ]
    for label, pattern in patterns:
        for match in re.finditer(pattern, cleaned, flags=re.IGNORECASE):
            found.append({"type": label, "value": match.group(0)})

    place_pattern = r"\b(?:in|to|at|near|from|around|visit)\s+([A-Z][A-Za-z'-]*(?:\s+[A-Z][A-Za-z'-]*){0,2})"
    for match in re.finditer(place_pattern, cleaned):
        value = match.group(1).strip()
        if value.lower() not in PLACE_STOPWORDS:
            found.append({"type": "Place", "value": value})

    return list({(item["type"], item["value"]): item for item in found}.values())


def analyze_request(text: str) -> dict[str, Any]:
    cleaned = _validate_text(text)
    intent = classify_intent(cleaned)
    return {**intent, "entities": extract_entities(cleaned)}


def download_model(model_id: str = MODEL_ID) -> str:
    """Download model/tokenizer to the standard Hugging Face local cache."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(model_id)
        AutoModelForSequenceClassification.from_pretrained(model_id)
        return model_id
    except Exception:
        if model_id != FAST_MODEL_ID:
            AutoTokenizer.from_pretrained(FAST_MODEL_ID)
            AutoModelForSequenceClassification.from_pretrained(FAST_MODEL_ID)
            return FAST_MODEL_ID
        raise


def analyze_samples() -> list[dict[str, Any]]:
    """Run a few reproducible English smoke examples for the notebook."""
    examples = [
        "The room was spotless and the staff were wonderful.",
        "The room was clean, but the food was expensive and the staff were friendly.",
    ]
    return [{"sample": sample, **analyze_text(sample)} for sample in examples]
