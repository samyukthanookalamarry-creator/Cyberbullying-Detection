import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

_STOP_WORDS = None
_LEMMATIZER = None


def ensure_project_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)


def ensure_nltk_resources() -> None:
    ensure_project_dirs()

    resources = ["stopwords", "wordnet", "omw-1.4"]
    for resource in resources:
        try:
            if resource == "omw-1.4":
                nltk.data.find("corpora/omw-1.4")
            else:
                nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


def get_nlp_components():
    global _STOP_WORDS, _LEMMATIZER

    ensure_nltk_resources()

    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))

    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()

    return _STOP_WORDS, _LEMMATIZER


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = text.strip()

    words = text.split()
    stop_words, lemmatizer = get_nlp_components()

    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(cleaned_words)
