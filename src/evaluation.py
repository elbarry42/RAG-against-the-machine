from .models import MinimalSource


def calculate_iou(chunk1: MinimalSource, chunk2: MinimalSource) -> float:
    """Return the IoU of two chunk spans, or 0 if in different files."""
    if chunk1.file_path != chunk2.file_path:
        return 0
    start = max(chunk1.first_character_index, chunk2.first_character_index)
    end = min(chunk1.last_character_index, chunk2.last_character_index)
    intersection = max(0, (end - start))
    length_chunk1 = chunk1.last_character_index - chunk1.first_character_index
    length_chunk2 = chunk2.last_character_index - chunk2.first_character_index
    union = length_chunk1 + length_chunk2 - intersection
    iou = intersection / union
    return iou
