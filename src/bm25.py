import re


def tokenize(text: str) -> list[str]:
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


def make_index(texts: list[str]) -> dict[str, dict[int, int]]:
    """Map each word to its count in each chunk (inverted index)."""
    catalogue: dict[str, dict[int, int]] = {}
    for number, text in enumerate(texts):
        for word in tokenize(text):
            if word not in catalogue:
                catalogue[word] = {}
            if number in catalogue[word]:
                catalogue[word][number] += 1
            else:
                catalogue[word][number] = 1
    return catalogue
