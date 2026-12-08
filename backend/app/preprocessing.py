import re
import unicodedata
from functools import lru_cache
import logging

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+(?=[\"'“‘(\[]*[A-Z0-9])")
logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    pieces = SENTENCE_BOUNDARY.split(cleaned.replace("\n", " "))
    return [piece.strip() for piece in pieces if piece.strip()]


def tokenize(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower())


@lru_cache(maxsize=1)
def _wordnet_lemmatizer():
    try:
        from nltk.corpus import wordnet
        from nltk.stem import WordNetLemmatizer

        wordnet.ensure_loaded()
        return WordNetLemmatizer()
    except LookupError:
        logger.warning("NLTK WordNet data is missing; lemmatization is skipped. See the setup instructions in README.md.")
        return None


def preprocess_tokens(text: str, remove_stopwords: bool = True) -> list[str]:
    words = tokenize(text)
    if remove_stopwords:
        words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    lemmatizer = _wordnet_lemmatizer()
    if lemmatizer is not None:
        words = [lemmatizer.lemmatize(word) for word in words]
    return words


def unique_sentences(sentences: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in sentences:
        key = " ".join(tokenize(sentence))
        if key and key not in seen:
            seen.add(key)
            unique.append(sentence)
    return unique
