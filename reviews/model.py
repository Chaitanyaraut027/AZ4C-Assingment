"""Model construction and supervised training for review theme and sentiment."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .preprocess import preprocess_batch

WORD_TOKEN_PATTERN = r"(?u)\b\w+\b|[!?😤😡🤬😞👎😋👍❤️😍🔥🤷😐👏🙏]+"
THEME_REGULARIZATION_C = 0.8
SENTIMENT_REGULARIZATION_C = 0.5
RANDOM_STATE = 42


def build_classifier_pipeline(c_value: float) -> Pipeline:
    """Create a Word (1-2) + Character (3-5) TF-IDF pipeline with a LinearSVC classifier."""
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=WORD_TOKEN_PATTERN,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=2,
            ),
        ),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LinearSVC(C=c_value, random_state=RANDOM_STATE)),
    ])


def train_models(
    rows: list[dict],
    valid_themes: tuple[str, ...],
    valid_sentiments: tuple[str, ...],
) -> tuple[Pipeline, Pipeline]:
    """Train separate supervised theme and sentiment LinearSVC models on labelled rows."""
    labelled = [
        row
        for row in rows
        if row.get("theme") in valid_themes and row.get("sentiment") in valid_sentiments
    ]
    if not labelled:
        raise ValueError("No valid labelled reviews found for training.")

    x_train = preprocess_batch([row.get("text", "") for row in labelled])
    y_theme = [row["theme"] for row in labelled]
    y_sentiment = [row["sentiment"] for row in labelled]

    theme_model = build_classifier_pipeline(THEME_REGULARIZATION_C).fit(x_train, y_theme)
    sentiment_model = build_classifier_pipeline(SENTIMENT_REGULARIZATION_C).fit(x_train, y_sentiment)
    return theme_model, sentiment_model
