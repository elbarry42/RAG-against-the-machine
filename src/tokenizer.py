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
