import re
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from .models import MinimalSource


def split_words(text: str) -> list[str]:
    """Split text into lowercase words, plus the parts of snake_case names."""
    text = text.lower()
    result = []

    words = re.findall(r"\w+", text)

    for word in words:
        result.append(word)
        if "_" in word:
            splitted = word.split("_")
            for every_word in splitted:
                if len(every_word) > 0:
                    result.append(every_word)

    return result


def build_catalogue(
    texts: list[str], sources: list[MinimalSource]
) -> BM25Okapi:
    """Build a BM25 index from each chunk's words plus its file path."""
    tokenized_texts: list[list[str]] = []
    for text, source in zip(texts, sources):
        words = split_words(text) + split_words(source.file_path)
        tokenized_texts.append(words)

    return BM25Okapi(tokenized_texts)


def save_catalogue(
    index: BM25Okapi,
    sources: list[MinimalSource],
    texts: list[str],
    path: str,
) -> None:
    """Pickle the BM25 index, chunk sources and texts to path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump((index, sources, texts), f)


def load_catalogue(
    path: str,
) -> tuple[BM25Okapi, list[MinimalSource], list[str]]:
    """Load the BM25 index, chunk sources and texts pickled at path."""
    content: tuple[BM25Okapi, list[MinimalSource], list[str]]
    with open(path, "rb") as f:
        content = pickle.load(f)

    return content


def retrieve(
    index: BM25Okapi, sources: list[MinimalSource], question: str, k: int = 10
) -> list[MinimalSource]:
    """Return the top-k chunk sources for a question, skipping zero scores."""
    tokenized = split_words(question)
    scores = index.get_scores(tokenized)
    best_numbers = scores.argsort()[::-1][:k]

    result = []
    for number in best_numbers:
        if scores[number] > 0:
            result.append(sources[number])

    return result
