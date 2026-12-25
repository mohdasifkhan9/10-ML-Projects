"""TF-IDF + Logistic Regression sentiment pipeline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.preprocessing import preprocess_review


def build_sentiment_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_review,
                    ngram_range=(1, 2),
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    C=1.5,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )
