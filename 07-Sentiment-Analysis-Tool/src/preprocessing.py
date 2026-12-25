"""NLTK-based text preprocessing for IMDb Sentiment Analysis."""

import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")

_STEMMER = PorterStemmer()
# Preserve negation words because they flip sentiment!
_STOPWORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never", "neither", "n't"}


def preprocess_review(text: str) -> str:
    """Clean HTML tags, lowercase, remove stopwords (keeping negations), and stem with NLTK."""
    cleaned = HTML_TAG_RE.sub(" ", str(text).lower())
    cleaned = NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = SPACE_RE.sub(" ", cleaned).strip()
    tokens = [_STEMMER.stem(tok) for tok in cleaned.split() if tok not in _STOPWORDS and len(tok) > 1]
    return " ".join(tokens)
