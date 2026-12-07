from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .corpus import Message
from .io import read_json, write_json


def vectorizer(vocabulary=None):
    return TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                           min_df=2, sublinear_tf=True, lowercase=False, vocabulary=vocabulary)


@dataclass
class FastModel:
    vectorizer: TfidfVectorizer
    coefficients: np.ndarray
    bias: float

    @classmethod
    def fit(cls, rows: list[Message], seed: int, weights=None):
        features = vectorizer()
        matrix = features.fit_transform([r.text for r in rows])
        model = LogisticRegression(C=5, class_weight="balanced", solver="liblinear", random_state=seed)
        model.fit(matrix, [r.label for r in rows], sample_weight=weights)
        return cls(features, model.coef_[0], float(model.intercept_[0]))

    def scores(self, texts):
        return expit(self.vectorizer.transform(texts) @ self.coefficients + self.bias)

    def save(self, directory: Path):
        directory.mkdir()
        vocab = {word: int(i) for word, i in self.vectorizer.vocabulary_.items()}
        write_json(directory / "vocabulary.json", vocab)
        np.savez_compressed(directory / "weights.npz", coef=self.coefficients,
                            bias=self.bias, idf=self.vectorizer.idf_)

    @classmethod
    def load(cls, directory: Path):
        features = vectorizer(read_json(directory / "vocabulary.json"))
        with np.load(directory / "weights.npz", allow_pickle=False) as data:
            features.idf_ = data["idf"]
            return cls(features, data["coef"], float(data["bias"]))
