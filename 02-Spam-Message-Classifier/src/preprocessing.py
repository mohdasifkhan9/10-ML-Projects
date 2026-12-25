"""Text preprocessing utilities with step-by-step explanation support."""

import re


URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)*\b")
PUNCT_PATTERN = re.compile(r"[^a-z0-9\s_]")
SPACE_PATTERN = re.compile(r"\s+")


def explain_text_preprocessing(text: str) -> dict[str, str]:
    """Return intermediate steps of text cleaning for educational display."""
    raw = str(text)
    lowercased = raw.lower()
    urls_replaced = URL_PATTERN.sub(" __url__ ", lowercased)
    numbers_replaced = NUMBER_PATTERN.sub(" __num__ ", urls_replaced)
    punct_removed = PUNCT_PATTERN.sub(" ", numbers_replaced)
    cleaned = SPACE_PATTERN.sub(" ", punct_removed).strip()
    return {
        "original": raw,
        "lowercased": lowercased,
        "urls_normalized": urls_replaced,
        "numbers_normalized": numbers_replaced,
        "cleaned": cleaned,
    }


def clean_text(text: str) -> str:
    """Clean a single SMS message for TF-IDF vectorization."""
    return explain_text_preprocessing(text)["cleaned"]
