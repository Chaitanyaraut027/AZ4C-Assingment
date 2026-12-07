"""Text preprocessing and linguistic cue extraction for customer reviews."""
from __future__ import annotations

import re

POS_EMOJI_PATTERN = re.compile(r"[😋👍❤️😍🔥😊🎉✨🥳💯🙏]")
NEG_EMOJI_PATTERN = re.compile(r"[😤😡🤬😞👎💔😒😢😭]")
NEU_EMOJI_PATTERN = re.compile(r"[🤷😐😶]")
ITEM_SWAP_PATTERN = re.compile(r"\bordered\b.{1,40}\bgot\b|\bsent\b.{1,30}\binstead\b", re.I)
SARCASM_PATTERN = re.compile(
    r"\b(only \d+ min|super fast.{0,25}\d+ min|thanks for.{0,20}surprise|free fridge|1 star)\b",
    re.I,
)


def preprocess_text(text: str | None) -> str:
    """Normalize whitespace and append sparse cue tokens for swaps, sarcasm, and emojis."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""

    tags: list[str] = []
    if ITEM_SWAP_PATTERN.search(cleaned):
        tags.append("__item_swap__")
    if SARCASM_PATTERN.search(cleaned):
        tags.append("__sarcasm_cue__")
    if POS_EMOJI_PATTERN.search(cleaned):
        tags.append("__pos_emoji__")
    if NEG_EMOJI_PATTERN.search(cleaned):
        tags.append("__neg_emoji__")
    if NEU_EMOJI_PATTERN.search(cleaned):
        tags.append("__neu_emoji__")

    return f"{cleaned} {' '.join(tags)}" if tags else cleaned


def preprocess_batch(texts: list[str]) -> list[str]:
    """Apply `preprocess_text` to every review in a batch."""
    return [preprocess_text(text) for text in texts]
