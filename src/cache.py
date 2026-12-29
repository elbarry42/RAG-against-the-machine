import json
from pathlib import Path


def load_cache(cache_path: str) -> dict[str, str]:
    """Load the cache from a JSON file, or an empty dict if unreadable."""
    try:
        with open(cache_path, "r", encoding="utf-8") as file:
            content: dict[str, str] = json.load(file)
    except (OSError, json.JSONDecodeError):
        content = {}
        return content

    if not isinstance(content, dict):
        return {}

    return content


def save_cache(dictionary: dict[str, str], cache_path: str) -> None:
    """Write the cache dictionary to a JSON file."""
    try:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as file:
            json.dump(dictionary, file, indent=2)
    except OSError as e:
        print(f"Warning: cannot write the cache to {cache_path} ({e}).")


def make_key(question: str, k: int) -> str:
    """Build the cache key from k and the question."""
    key = f"{k} | {question}"
    return key
