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
