from .models import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalSearchResults,
)


class CommandLineInterface:
    """Fire command-line interface: one method per command."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Chunk the corpus and save the BM25 index to disk."""
        pass

    def search(self, question: str, k: int = 10) -> MinimalSearchResults:
        """Return the top-k chunks for one question."""
        print(f"print the commande {question} and param {k}")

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
