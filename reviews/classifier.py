"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say. `load_reviews` is done for you.
Use any approach you like (rules, a trained model, an AI model through llm.py, or a mix): RESEARCH.md says why.
You may add files, modules and packages (list them in requirements.txt), but keep these two functions importable
as `from reviews import classify, weekly_report`.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from sklearn.pipeline import Pipeline

from .model import train_models
from .preprocess import preprocess_batch

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"
WEEK_DAYS = 7
TOP_PROBLEMS_LIMIT = 3

_CACHED_MODELS: tuple[Pipeline, Pipeline] | None = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _get_models() -> tuple[Pipeline, Pipeline]:
    """Train models once from DATA and cache them in memory for fast reuse."""
    global _CACHED_MODELS
    if _CACHED_MODELS is not None:
        return _CACHED_MODELS
    if not DATA.exists():
        raise FileNotFoundError(
            f"{DATA} not found. Run `python data/generate.py --me <your email>` before classifying reviews."
        )
    _CACHED_MODELS = train_models(load_reviews(DATA), THEMES, SENTIMENTS)
    return _CACHED_MODELS


def _has_existing_labels(review: dict) -> bool:
    """Return True when both theme and sentiment are non-empty strings."""
    theme = str(review.get("theme") or "").strip()
    sentiment = str(review.get("sentiment") or "").strip()
    return bool(theme and sentiment)


def _parse_iso_date(date_text: str) -> date:
    """Parse a YYYY-MM-DD date string with a clear error on invalid values."""
    try:
        return date.fromisoformat(str(date_text).strip())
    except ValueError as exc:
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {date_text!r}") from exc


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []
    theme_model, sentiment_model = _get_models()
    processed = preprocess_batch(texts)
    predicted_themes = theme_model.predict(processed)
    predicted_sentiments = sentiment_model.predict(processed)
    return [
        {"theme": str(theme), "sentiment": str(sentiment)}
        for theme, sentiment in zip(predicted_themes, predicted_sentiments)
    ]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    start_date = _parse_iso_date(week_start)
    if not reviews:
        return []
    end_date = start_date + timedelta(days=WEEK_DAYS - 1)

    in_week: list[tuple[int, date, dict]] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for orig_index, review in enumerate(reviews):
        review_date = _parse_iso_date(review["date"])
        if not (start_date <= review_date <= end_date):
            continue
        pos = len(in_week)
        in_week.append((orig_index, review_date, review))
        if not _has_existing_labels(review):
            missing_indices.append(pos)
            missing_texts.append(review["text"])

    predicted = classify(missing_texts) if missing_texts else []
    predicted_by_pos = dict(zip(missing_indices, predicted))

    counts: dict[str, int] = defaultdict(int)
    earliest_example: dict[str, tuple[date, int, str]] = {}

    for pos, (orig_index, review_date, review) in enumerate(in_week):
        labels = predicted_by_pos.get(pos, review)
        theme = str(labels["theme"]).strip()
        sentiment = str(labels["sentiment"]).strip()
        if sentiment != "negative" or theme == "other" or theme not in THEMES:
            continue
        counts[theme] += 1
        candidate = (review_date, orig_index, review["text"])
        if theme not in earliest_example or candidate[:2] < earliest_example[theme][:2]:
            earliest_example[theme] = candidate

    top_themes = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_PROBLEMS_LIMIT]
    return [
        {"theme": theme, "count": count, "example": earliest_example[theme][2]}
        for theme, count in top_themes
    ]
