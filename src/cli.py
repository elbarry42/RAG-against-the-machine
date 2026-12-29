import pickle
from tqdm import tqdm
from pathlib import Path
from pydantic import ValidationError
from .evaluation import calculate_recall
from .models import (
    StudentSearchResultsAndAnswer,
    StudentSearchResults,
    MinimalSearchResults,
    UnansweredQuestion,
    AnsweredQuestion,
    MinimalAnswer,
    RagDataset,
)
from .chunker import read_folder
from .cache import load_cache, save_cache, make_key
from .bm25 import build_catalogue, save_catalogue, load_catalogue, retrieve


class CommandLineInterface:
    """Fire command-line interface: one method per command."""

    def index(
        self,
        corpus_path: str = "data/raw",
        pkl_file_path: str = "data/processed/catalogue.pkl",
        max_chunk_size: int = 2000,
        cache_path: str = "data/processed/cache.json",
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
            print(f"Error: no readable .py, .md, .txt file in {corpus_path}.")
            return None

        index = build_catalogue(texts, sources)
        try:
            save_catalogue(index, sources, texts, pkl_file_path)
        except OSError as e:
            print(
                f"Error: cannot save the index to {pkl_file_path} ({e})."
            )
            return None

        try:
            Path(cache_path).unlink(missing_ok=True)
        except OSError as e:
            print(
                "Warning: index saved, "
                f"but cannot delete the old cache {cache_path} ({e})."
            )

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
            index, sources, _ = load_catalogue(pkl_file_path)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as e:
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
        except (OSError, ValidationError, UnicodeDecodeError) as e:
            print(f"Error: cannot read the dataset at {dataset_path} ({e}).")
            return None

        try:
            index, sources, _ = load_catalogue(pkl_file_path)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as e:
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

    def answer(
        self,
        question: str,
        pkl_file_path: str = "data/processed/catalogue.pkl",
        k: int = 10,
        cache_path: str = "data/processed/cache.json",
    ) -> str | None:
        """Retrieve the top-k chunks for a question and generate an answer."""
        if not isinstance(question, str):
            print(f"Error: the question must be a string, got {question}")
            return None

        if not isinstance(k, int) or k < 1:
            print(f"Error: k must be a positive integer, got {k}")
            return None

        loaded_cache = load_cache(cache_path)
        key = make_key(question, k)
        content = loaded_cache.get(key)

        if key in loaded_cache:
            return content

        try:
            index, sources, _ = load_catalogue(pkl_file_path)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as e:
            print(
                f"Error: cannot read the index at {pkl_file_path} ({e}). "
                "Run the index command first."
            )
            return None

        results = retrieve(index, sources, question, k)
        if not results:
            print("No relevant chunk found for this question.")
            return None

        from .generator import read_chunk, load_qwen, build_prompt, generate

        chunks_read = []
        try:
            for result in results:
                chunks_read.append(read_chunk(result))
        except OSError as e:
            print(
                f"Error: cannot read a chunk from the corpus ({e}). "
                "Re-run the index command."
            )
            return None

        tokenizer, model = load_qwen()

        prompt_built = build_prompt(question, chunks_read)
        generated = generate(tokenizer, model, prompt_built)

        loaded_cache[key] = generated
        save_cache(loaded_cache, cache_path)

        return generated

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = (
            "data/output/search_results_and_answer/UnansweredQuestions"
        ),
    ) -> None:
        """Generate an answer for each question of a search results file."""
        try:
            with open(
                student_search_results_path, "r", encoding="utf-8"
            ) as file:
                content = file.read()
                searched = StudentSearchResults.model_validate_json(content)
        except (OSError, ValidationError, UnicodeDecodeError) as e:
            print(
                "Error: cannot read searched results "
                f"at {student_search_results_path} ({e})."
            )
            return None

        from .generator import read_chunk, load_qwen, build_prompt, generate

        tokenizer, model = load_qwen()

        answers = []
        for search in tqdm(searched.search_results):
            chunks_read = []
            for item in search.retrieved_sources:
                try:
                    chunks_read.append(read_chunk(item))
                except OSError:
                    continue

            prompt_built = build_prompt(search.question, chunks_read)

            generated = generate(tokenizer, model, prompt_built)
            answers.append(
                MinimalAnswer(
                    question_id=search.question_id,
                    question=search.question,
                    retrieved_sources=search.retrieved_sources,
                    answer=generated,
                )
            )

        final_results = StudentSearchResultsAndAnswer(
            search_results=answers, k=searched.k
        )

        path = Path(save_directory) / Path(student_search_results_path).name
        try:
            Path(save_directory).mkdir(parents=True, exist_ok=True)
            text = final_results.model_dump_json(indent=2)
            path.write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"Error: cannot write the results to {path} ({e}).")
            return None

        print(f"Saved student_search_results_and_answer to {path}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Compute the recall@k of search results against a dataset."""
        try:
            with (
                open(
                    student_search_results_path, "r", encoding="utf-8"
                ) as file1,
                open(dataset_path, "r", encoding="utf-8") as file2,
            ):
                content1 = file1.read()
                content2 = file2.read()
                searched = StudentSearchResults.model_validate_json(content1)
                dataset = RagDataset.model_validate_json(content2)
        except (OSError, ValidationError, UnicodeDecodeError) as e:
            print(
                f"Error: cannot read {student_search_results_path} or "
                f"{dataset_path} ({e})"
            )
            return None

        if not dataset.rag_questions:
            print(f"Error: {dataset_path} contains no questions.")
            return None

        dictionary = {}
        for item in searched.search_results:
            dictionary[item.question_id] = item.retrieved_sources

        for value in (1, 3, 5, 10):
            result = 0.0
            for data in dataset.rag_questions:
                if not isinstance(data, AnsweredQuestion):
                    print(
                        f"Error: {dataset_path} has no sources, "
                        "give an AnsweredQuestions file."
                    )
                    return None

                recall = calculate_recall(
                    data.sources, dictionary.get(data.question_id, []), value
                )
                result += recall

            m = result / len(dataset.rag_questions)

            print(f"recall@{value}: {m}")
