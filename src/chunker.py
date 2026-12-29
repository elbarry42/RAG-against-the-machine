from pathlib import Path
from .models import MinimalSource


def make_pairs(
    result: list[int], text: str, max_chunk_size: int = 2000
) -> list[tuple[int, int]]:
    """Turn cut positions into (start, end) spans <= max_chunk_size."""
    couples = []
    for k in range(len(result) - 1):
        start = result[k]
        end = result[k + 1]

        while end - start > max_chunk_size:
            find = text.rfind("\n", start, start + max_chunk_size)

            if find == -1:
                cut = start + max_chunk_size
            else:
                cut = find + 1

            pair = (start, cut)
            couples.append(pair)
            start = cut

        if end - start > 0:
            pair = (start, end)
            couples.append(pair)

    return couples


def cut_markdown_file(
    text: str, max_chunk_size: int = 2000
) -> list[tuple[int, int]]:
    """Cut markdown at headings into (start, end) spans <= max_chunk_size."""
    i = 0
    token = False
    result = [0]
    for line in text.splitlines(keepends=True):
        if line.startswith("```"):
            token = not token
        if line.startswith("#") and not token:
            result.append(i)
        i += len(line)
    result.append(i)

    return make_pairs(result, text, max_chunk_size)


def cut_python_file(
    text: str, max_chunk_size: int = 2000
) -> list[tuple[int, int]]:
    """Cut python at def/class/@ into (start, end) spans <= max_chunk_size."""
    i = 0
    token = False
    result = [0]
    for line in text.splitlines(keepends=True):
        if line.startswith(("def ", "class ", "@")) and not token:
            result.append(i)
        token = line.startswith("@")
        i += len(line)
    result.append(i)

    return make_pairs(result, text, max_chunk_size)


def read_folder(
    folder: str, max_chunk_size: int = 2000
) -> tuple[list[MinimalSource], list[str]]:
    """Cut a folder's .py/.md/.txt files into chunk sources and texts."""
    sources: list[MinimalSource] = []
    texts: list[str] = []

    for file in Path(folder).rglob("*"):
        if file.suffix not in (".md", ".txt", ".py"):
            continue

        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        if file.suffix == ".py":
            pairs = cut_python_file(text, max_chunk_size)
        else:
            pairs = cut_markdown_file(text, max_chunk_size)

        for start, end in pairs:
            texts.append(text[start:end])
            sources.append(
                MinimalSource(
                    file_path=str(file),
                    first_character_index=start,
                    last_character_index=end,
                )
            )

    return sources, texts
