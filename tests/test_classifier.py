"""Comprehensive unit tests for classification and weekly reporting."""
from __future__ import annotations

import pytest

import reviews.classifier as classifier_module
from reviews import SENTIMENTS, THEMES, classify, weekly_report


def test_classify_empty_and_single_review():
    assert classify([]) == []
    single = classify(["food was cold"])
    assert len(single) == 1
    assert set(single[0].keys()) == {"theme", "sentiment"}
    assert single[0]["theme"] == "cold_food"
    assert single[0]["sentiment"] == "negative"


def test_classify_output_structure_and_length():
    inputs = [
        "biryani was ice cold",
        "loved the dosa 😋",
        "it was ok",
        "app crashed during payment",
        "rider was rude",
    ]
    got = classify(inputs)
    assert len(got) == len(inputs)
    for item in got:
        assert set(item.keys()) == {"theme", "sentiment"}
        assert item["theme"] in THEMES
        assert item["sentiment"] in SENTIMENTS


def test_classify_sarcasm_negation_and_wrong_item():
    got = classify([
        "great, only 90 minutes late 👏",
        "food was not warm at all",
        "ordered dosa, got idli instead",
    ])
    assert got[0] == {"theme": "late_delivery", "sentiment": "negative"}
    assert got[1] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[2] == {"theme": "wrong_item", "sentiment": "negative"}


def test_classify_praise_neutral_and_unrelated_complaints():
    got = classify([
        "loved the paneer tikka 😋",
        "it was ok, nothing special 🤷",
        "taste was too salty and bad",
    ])
    assert got[0] == {"theme": "other", "sentiment": "positive"}
    assert got[1]["theme"] == "other" and got[1]["sentiment"] == "neutral"
    assert got[2]["theme"] == "other" and got[2]["sentiment"] == "negative"


def test_classify_hinglish_and_typos():
    got = classify([
        "khana bilkul thanda tha 😞",
        "rider ne badtameezi ki",
        "app crased during payment",
    ])
    assert got[0] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[1] == {"theme": "rude_staff", "sentiment": "negative"}
    assert got[2] == {"theme": "app_issue", "sentiment": "negative"}


def test_weekly_report_empty_and_all_outside_window():
    assert weekly_report([], "2026-10-05") == []
    outside = [
        {"date": "2026-10-04", "text": "day before", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-12", "text": "day after", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(outside, "2026-10-05") == []


def test_weekly_report_invalid_date_raises():
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        weekly_report([], "05-10-2026")


def test_weekly_report_seven_day_window_exclusions_and_top_three_limit():
    reviews = [
        # Outside window
        {"date": "2026-10-04", "text": "before window", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-12", "text": "after window", "theme": "price", "sentiment": "negative"},
        # Excluded non-negative or "other"
        {"date": "2026-10-05", "text": "great delivery", "theme": "late_delivery", "sentiment": "positive"},
        {"date": "2026-10-05", "text": "ok delivery", "theme": "late_delivery", "sentiment": "neutral"},
        {"date": "2026-10-05", "text": "too spicy", "theme": "other", "sentiment": "negative"},
        # 4 distinct negative themes inside 2026-10-05 .. 2026-10-11 (inclusive)
        {"date": "2026-10-05", "text": "cold 1", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "cold 2", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-07", "text": "cold 3", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-08", "text": "price 1", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-09", "text": "price 2", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-11", "text": "app 1", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-10-11", "text": "rude 1", "theme": "rude_staff", "sentiment": "negative"},
    ]
    # app_issue (1) vs rude_staff (1): alphabetical tie-break selects app_issue
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 3, "example": "cold 1"},
        {"theme": "price", "count": 2, "example": "price 1"},
        {"theme": "app_issue", "count": 1, "example": "app 1"},
    ]


def test_weekly_report_earliest_date_and_same_date_input_order():
    reviews = [
        {"date": "2026-10-07", "text": "later date", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "same date first", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "same date second", "theme": "cold_food", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 3, "example": "same date first"},
    ]


def test_weekly_report_reuses_existing_labels_without_calling_classify(monkeypatch):
    def fail_if_called(texts):
        raise AssertionError("classify() should not be called when labels already exist")

    monkeypatch.setattr(classifier_module, "classify", fail_if_called)
    reviews = [
        {"date": "2026-10-05", "text": "any text", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "price", "count": 1, "example": "any text"},
    ]


def test_weekly_report_classifies_partial_or_missing_labels_with_mock(monkeypatch):
    captured_texts: list[str] = []

    def fake_classify(texts: list[str]) -> list[dict]:
        captured_texts.extend(texts)
        mapping = {
            "missing both": {"theme": "wrong_item", "sentiment": "negative"},
            "missing sentiment": {"theme": "app_issue", "sentiment": "negative"},
            "missing theme": {"theme": "late_delivery", "sentiment": "negative"},
        }
        return [mapping[t] for t in texts]

    monkeypatch.setattr(classifier_module, "classify", fake_classify)
    reviews = [
        {"date": "2026-10-05", "text": "already labelled", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "missing both"},
        {"date": "2026-10-06", "text": "missing sentiment", "theme": "app_issue", "sentiment": ""},
        {"date": "2026-10-07", "text": "missing theme", "theme": "", "sentiment": "negative"},
    ]
    snapshot = [dict(r) for r in reviews]
    report = weekly_report(reviews, "2026-10-05")

    assert reviews == snapshot
    assert captured_texts == ["missing both", "missing sentiment", "missing theme"]
    assert report == [
        {"theme": "app_issue", "count": 1, "example": "missing sentiment"},
        {"theme": "cold_food", "count": 1, "example": "already labelled"},
        {"theme": "late_delivery", "count": 1, "example": "missing theme"},
    ]
