from .models import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalSearchResults,
    UnansweredQuestion
)
from .chunker import read_folder
from .bm25 import build_catalogue, save, read, retrieve


class CommandLineInterface:
    """Fire command-line interface: one method per command."""

    def index(
        self,
        corpus_path: str = "data/raw",
        pkl_file_path: str = "data/processed/catalogue.pkl",
        max_chunk_size: int = 2000,
    ) -> None:
        """Chunk the corpus and save the BM25 index to disk."""
        if (
            not isinstance(max_chunk_size, int)
            or max_chunk_size < 1
            or max_chunk_size > 2000
        ):
            print(
                f"Error: --max_chunk_size must be an integer "
                f"between 1 and 2000, got {max_chunk_size}."
            )
            return None
        sources, texts = read_folder(corpus_path, max_chunk_size)
        if len(sources) == 0:
            print(f"Error: no .py, .md or .txt file found in {corpus_path}.")
            return None
        index = build_catalogue(texts)
        save(index, sources, texts, pkl_file_path)
        print(f"Ingestion complete! Indices saved under {pkl_file_path}")

    def search(
        self,
        question: str,
        k: int = 10,
        pkl_file_path: str = "data/processed/catalogue.pkl",
    ) -> MinimalSearchResults | None:
        """Return the top-k chunks for one question."""
        if not isinstance(question, str):
            print(f"Error: the question must be a string, got {question}")
            return None
        if not isinstance(k, int) or k < 1:
            print(f"Error: k must be a positive integer, got {k}")
            return None
        try:
            index, sources, _ = read(pkl_file_path)
        except OSError as e:
            print(
                f"Error: cannot read the index at {pkl_file_path} ({e}). "
                "Run the index command first."
            )
            return None
        result = retrieve(index, sources, question, k)
        identifier = UnansweredQuestion(question=question)
        search_results = MinimalSearchResults(
            question_id=identifier.question_id,
            question=identifier.question,
            retrieved_sources=result,
        )
        return search_results

    def search_dataset(
        self, dataset_path: str, save_directory: str, k: int = 10
    ) -> StudentSearchResults:
        """Search every dataset question and save the results as JSON."""
        print(
            f"print the commande {dataset_path} "
            f"and {save_directory} and param {k}"
        )

    def answer(self, question: str, k: int = 10) -> str:
        """Retrieve the top-k chunks for a question and generate an answer."""
        print(f"print the commande {question} and param {k}")

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> StudentSearchResultsAndAnswer:
        """Generate an answer for each question of a search results file."""
        print(
            f"print the commande {student_search_results_path} "
            f"and {save_directory}"
        )

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> str:
        """Compute the recall@k of search results against a dataset."""
        print(
            f"print the commande {student_search_results_path} "
            f"and {dataset_path}"
        )
