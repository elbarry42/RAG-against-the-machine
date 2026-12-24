from tqdm import tqdm
from pathlib import Path
from pydantic import ValidationError
from .models import (
    StudentSearchResultsAndAnswer,
    StudentSearchResults,
    MinimalSearchResults,
    UnansweredQuestion,
    RagDataset,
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
            print(f"Error: the question must be a o jstring, got {question}")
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
        self,
        dataset_path: str,
        save_directory: str = "data/output/search_results",
        pkl_file_path: str = "data/processed/catalogue.pkl",
        k: int = 10,
    ) -> None:
        """Search every dataset question and save the results as JSON."""
        if not isinstance(k, int) or k < 1:
            print(f"Error: k must be a positive integer, got {k}")
            return None
        try:
            with open(dataset_path, "r", encoding="utf-8") as file:
                content = file.read()
                dataset = RagDataset.model_validate_json(content)
        except (OSError, ValidationError) as e:
            print(f"Error: cannot read the dataset at {dataset_path} ({e}).")
            return None
        try:
            index, sources, _ = read(pkl_file_path)
        except OSError as e:
            print(
                f"Error: cannot read the index at {pkl_file_path} ({e}). "
                "Run the index command first."
            )
            return None
        result = []
        for item in tqdm(dataset.rag_questions):
            retrieved_result = retrieve(
                index,
                sources,
                item.question,
                k,
            )
            result.append(
                MinimalSearchResults(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=retrieved_result,
                )
            )
        search_result = StudentSearchResults(search_results=result, k=k)
        path = Path(save_directory) / Path(dataset_path).name
        try:
            Path(save_directory).mkdir(parents=True, exist_ok=True)
            text = search_result.model_dump_json(indent=2)
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"Error: cannot write the results to {path} ({e}).")
            return None
        print(f"Saved student_search_results to {path}")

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
