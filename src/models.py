import uuid
from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A character span of one corpus file, end index excluded."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A dataset question; a random UUID is used when no id is given."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference answer and sources (ground truth)."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """The content of a dataset JSON file: a list of questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The top-k sources retrieved for one question, best match first."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The search results for one question plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset; k is the max sources per question."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset; k is the max sources per question."""

    search_results: list[MinimalAnswer]
    k: int
