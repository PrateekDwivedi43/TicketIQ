"""Lexicon sentiment (VADER) and a keyword escalation flag.

Neither is a trained or validated model. Sentiment is not urgency: a polite message can
report an outage.
"""

import re
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

_ESCALATION = {
    "outage": r"\boutages?\b",
    "service down": r"\b(is|are|went|gone) (down|offline)\b",
    "data loss": r"\bdata (loss|was lost|corruption)\b|\blost (all )?(our |the )?data\b",
    "security": r"\b(data breach|security (breach|incident)|unauthori[sz]ed access|ransomware)\b",
    "all users": r"\b(all|every) (users?|customers?)\b.{0,40}\b(cannot|can't|unable|affected)\b",
}
_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in _ESCALATION.items()}


@lru_cache(maxsize=4)
def _analyzer(data_dir: str) -> SentimentIntensityAnalyzer:
    if data_dir not in nltk.data.path:
        nltk.data.path.insert(0, data_dir)
    return SentimentIntensityAnalyzer()


def ensure_lexicon(data_dir: Path) -> None:
    """Download the VADER lexicon (about 100 KB) into the project if it is not there."""
    present = (data_dir / "sentiment" / "vader_lexicon.zip").exists()
    if not present and not nltk.download("vader_lexicon", download_dir=str(data_dir), quiet=True):
        raise RuntimeError("could not download the VADER lexicon")


def sentiment(text: str, data_dir: Path) -> dict:
    """VADER's conventional cut-offs: compound >= 0.05 positive, <= -0.05 negative."""
    compound = _analyzer(str(data_dir)).polarity_scores(text)["compound"]
    label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
    return {
        "label": label,
        "compound": round(compound, 4),
        "method": "VADER lexicon",
        "validated": False,
    }


def escalation_flags(text: str) -> list[str]:
    """Names of keyword rules that match. A prompt for human review, not a priority label."""
    return [name for name, pattern in _PATTERNS.items() if pattern.search(text)]
