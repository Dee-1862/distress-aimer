"""Infer valence, arousal and dominance from text with a small model fitted on EmoBank.

EmoBank is CC BY-SA 4.0. The model is a ridge regression on word and character
n-grams. Its accuracy is modest and weakest for dominance, so every value it gives is
INFERRED and noisy, never a label.

Inputs:
    emobank.csv under data/raw/emobank/, and any text.
Outputs:
    Estimates on a -1 to 1 scale, with test-split correlations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline, make_union

from prey_sim.data.registry import RAW_DIR, DatasetEntry, register

EMOBANK_PATH = RAW_DIR / "emobank" / "emobank.csv"
DIMENSIONS = ("V", "A", "D")


class VadModel:
    """Word and character n-gram ridge regression for V, A and D.

    Inputs:
        frame: Table with columns text, split, V, A and D on a 1 to 5 scale.
        source: "REAL (EmoBank)" or "SYNTHETIC".
    Outputs:
        A fitted model with test correlations.
    """

    def __init__(self, frame: pd.DataFrame, source: str) -> None:
        """Fit on the training split and score on the test split.

        Inputs:
            frame: Annotated sentences.
            source: Provenance label.
        Outputs:
            None.
        """
        train = frame[frame["split"] != "test"]
        test = frame[frame["split"] == "test"]
        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3),
        )
        self.pipeline = make_pipeline(features, Ridge(alpha=2.0))
        self.pipeline.fit(train["text"].astype(str), self._scale(train))
        self.source = source
        predicted = self.predict(test["text"].astype(str).tolist())
        actual = self._scale(test)
        self.test_correlation = {
            name: float(np.corrcoef(predicted[:, i], actual[:, i])[0, 1])
            for i, name in enumerate(DIMENSIONS)
        }

    def predict(self, texts: list[str]) -> np.ndarray:
        """Estimate V, A and D.

        Inputs:
            texts: Sentences or messages.
        Outputs:
            Array with one row per text, clipped to -1 to 1.
        """
        if not texts:
            return np.zeros((0, len(DIMENSIONS)))
        return np.clip(self.pipeline.predict(texts), -1.0, 1.0)

    def _scale(self, frame: pd.DataFrame) -> np.ndarray:
        """Map the 1 to 5 ratings onto -1 to 1.

        Inputs:
            frame: Annotated sentences.
        Outputs:
            Scaled ratings.
        """
        return (frame[list(DIMENSIONS)].to_numpy(dtype=float) - 3.0) / 2.0


def synthetic_frame() -> pd.DataFrame:
    """Build a tiny invented sample so the code runs without the corpus.

    Inputs:
        None.
    Outputs:
        SYNTHETIC table in the EmoBank shape.
    """
    rows = []
    words = {
        "glad": (4.4, 3.4, 3.6),
        "calm": (3.8, 1.8, 3.4),
        "worried": (1.8, 3.9, 2.2),
        "tired": (2.3, 1.9, 2.5),
        "furious": (1.5, 4.5, 3.5),
    }
    for number in range(100):
        word = list(words)[number % len(words)]
        valence, arousal, dominance = words[word]
        split = "train"
        if number % 4 == 0:
            split = "test"
        text = f"SYNTHETIC sentence {number}: I feel {word} today."
        rows.append(
            {"text": text, "split": split, "V": valence, "A": arousal, "D": dominance}
        )
    return pd.DataFrame(rows)


def load_vad_model(path: Path = EMOBANK_PATH) -> VadModel:
    """Fit on EmoBank, or on the invented sample when it is absent.

    Inputs:
        path: emobank.csv location.
    Outputs:
        Model. The source is recorded in DATASETS.md.
    """
    status = "SYNTHETIC"
    if path.exists():
        status = "REAL"
    register(
        DatasetEntry(
            name="EmoBank",
            url="https://github.com/JULIELab/EmoBank",
            license="CC-BY-SA 4.0 (README, checked 2026-12-05).",
            status=status,
            notes="Fits a small text VAD regressor. Raw file and fitted weights are "
            "not committed.",
        )
    )
    if path.exists():
        return VadModel(pd.read_csv(path).dropna(subset=["text"]), "REAL (EmoBank)")
    # TODO: run "python -m prey_sim.data.fetch --emobank" and rebuild.
    return VadModel(synthetic_frame(), "SYNTHETIC")
