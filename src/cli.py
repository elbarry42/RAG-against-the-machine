from .models import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalSearchResults,
    RagDataset,
)


class CommandLineInterface:
    def index(self, max_chunk_size: int = 2000) -> list[int]:
        pass

    def search(self, question: str, k: int = 10) -> list[MinimalSearchResults]:
        print(f"print the commande {question} and param {k}")

    def search_dataset(
        self, dataset_path: str, save_directory: str, k: int = 10
    ) -> StudentSearchResults:
        print(
            f"print the commande {dataset_path} "
            f"and {save_directory} and param {k}"
        )

    def answer(self, question: str, k: int = 10) -> str:
        print(f"print the commande {question} and param {k}")

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> StudentSearchResultsAndAnswer:
        print(
            f"print the commande {student_search_results_path} "
            f"and {save_directory}"
        )

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> str:
        print(
            f"print the commande {student_search_results_path} "
            f"and {dataset_path}"
        )
