import html
import re

from langdetect import DetectorFactory, LangDetectException, detect
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


DetectorFactory.seed = 0

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<[^>]*>")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")


def preprocess_review(text):
    cleaned = html.unescape(str(text))
    cleaned = HTML_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    try:
        if detect(cleaned) != "en":
            return ""
    except LangDetectException:
        return ""

    tokens = NON_ALNUM_PATTERN.sub(" ", cleaned.lower()).split()
    return " ".join(token for token in tokens if token not in ENGLISH_STOP_WORDS)
