"""TF-IDF + Multinomial Naive Bayes pipeline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text


def build_spam_pipeline() -> Pipeline:
    """Build TF-IDF + Multinomial Naive Bayes pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )
