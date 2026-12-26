from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizerBase,
    GenerationMixin,
)
from pathlib import Path
from .models import MinimalSource

MAX_CHARACTERS_FOR_CONTEXT = 20000


def read_chunk(chunk: MinimalSource) -> str:
    """Return the text of a chunk."""
    text = Path(chunk.file_path).read_text(encoding="utf-8")

    return text[chunk.first_character_index:chunk.last_character_index]


def load_qwen(
    model_name: str = "Qwen/Qwen3-0.6B",
) -> tuple[PreTrainedTokenizerBase, GenerationMixin]:
    """Load a model's tokenizer and float32 weights for CPU use."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="float32")

    return tokenizer, model


def build_prompt(question: str, texts: list[str]) -> list[dict[str, str]]:
    """Build the system and user messages, passages capped by the budget."""
    guideline = (
        "You are an assistant answering questions "
        "about vLLM code and documentation.\n"
        "Read the provided passages, "
        "use the ones that are relevant to answer the question, "
        "and ignore the others.\n"
        "If none of the passages relate to the question, "
        "answer only: I don't know.\n"
        "Answer in a few sentences.\n"
        "When the passages contain an exact command, endpoint, parameter, "
        "value or name that answers the question, copy it exactly.\n"
        "If the answer is a command, give the complete command "
        "with all its arguments."
    )

    total = 0
    numbered_texts = []
    for i, text in enumerate(texts, 1):
        if total + len(text) > MAX_CHARACTERS_FOR_CONTEXT:
            break
        else:
            numbered_texts.append(f"[{i}]\n{text}")
            total += len(text)

    joined = "\n\n".join(numbered_texts)
    context = f"Context:\n\n{joined}" "\n\n" f"Question:\n\n{question}"

    system = {"role": "system", "content": guideline}
    user = {"role": "user", "content": context}

    return [system, user]


def generate(
    tokenizer: PreTrainedTokenizerBase,
    model: GenerationMixin,
    messages: list[dict[str, str]],
    max_new_tokens: int = 200,
) -> str:
    """Return the answer the model writes for the chat messages."""
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(prompt_text, return_tensors="pt")
    outputs = model.generate(
        **inputs, do_sample=False, max_new_tokens=max_new_tokens
    )

    input_length = inputs["input_ids"].shape[1]
    response = tokenizer.decode(
        outputs[0][input_length:], skip_special_tokens=True
    )

    if not isinstance(response, str):
        return ""

    return response
