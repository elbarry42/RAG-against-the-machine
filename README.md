*This project has been created as part of the 42 curriculum by elbarry.*

# RAG against the machine

<div align="center">

![42 Badge](https://github.com/elbarry42/elbarry42/blob/main/42_badges/rag_against_the_machinem.png)

</div>

## Description

This project is a **Retrieval-Augmented Generation (RAG)** system that answers questions about the source code and documentation of vLLM 0.10.1.

A small language model alone does not know this codebase and tends to invent answers. A RAG system first **retrieves** the most relevant passages from the repository, then gives them to the model so that it **generates** an answer grounded in these passages.

The system:

- cuts the vLLM repository into small passages (*chunks*) with two strategies, one for Python code and one for Markdown/text;
- indexes these chunks with **BM25**, a lexical ranking algorithm;
- retrieves the top-k chunks for a question;
- generates an answer with **Qwen/Qwen3-0.6B**, running locally on CPU;
- evaluates retrieval quality with **recall@k** against reference datasets.

Everything is exposed through a command line interface built with Python Fire: `index`, `search`, `search_dataset`, `answer`, `answer_dataset` and `evaluate`.

## Instructions

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- About 3 GB of free disk space (CPU-only PyTorch, transformers and the Qwen weights) and about 3 GB of free RAM to generate answers. No GPU is needed.

### Installation

```bash
make install        # same as: uv sync
```

PyTorch is installed from the official CPU-only wheel index (configured in `pyproject.toml`), which keeps the installation much smaller than the default CUDA build. The Qwen weights (about 1.5 GB) are downloaded from Hugging Face the first time an answer is generated.

### Data layout

The data is not stored in the repository. It is expected in this layout:

```
data/raw/vllm-0.10.1/                       # the corpus (vLLM repository)
data/datasets/UnansweredQuestions/          # questions only
data/datasets/AnsweredQuestions/            # questions + reference answers and sources
data/processed/                             # created by `index`
data/output/search_results/<Scope>/         # created by `search_dataset`
data/output/search_results_and_answer/<Scope>/  # created by `answer_dataset`
```

### Running

All commands are run from the repository root:

```bash
uv run python -m src <command> [options]
```

| Command | Main options (default) | What it does |
|---|---|---|
| `index` | `--corpus_path` (`data/raw`), `--pkl_file_path` (`data/processed/catalogue.pkl`), `--max_chunk_size` (2000, at most 2000), `--cache_path` (`data/processed/cache.json`) | Chunks the corpus, builds the BM25 index, saves it and clears the answer cache |
| `search` | `question`, `--k` (10), `--pkl_file_path` | Prints the top-k chunks for one question |
| `search_dataset` | `--dataset_path`, `--k` (10), `--save_directory` (`data/output/search_results`), `--pkl_file_path` | Searches every question of a dataset and saves a `StudentSearchResults` JSON file |
| `answer` | `question`, `--k` (10), `--pkl_file_path`, `--cache_path` (`data/processed/cache.json`) | Retrieves the top-k chunks and prints Qwen's answer (from the cache if the same question was already asked with the same `k`) |
| `answer_dataset` | `--student_search_results_path`, `--save_directory` (`data/output/search_results_and_answer/UnansweredQuestions`) | Answers every question of a search results file and saves a `StudentSearchResultsAndAnswer` JSON file |
| `evaluate` | `--student_search_results_path`, `--dataset_path` | Prints recall@1, @3, @5 and @10 of a search results file against an answered dataset |

### Makefile

| Rule | Effect |
|---|---|
| `make install` | `uv sync` |
| `make run` | `uv run python -m src` (lists the commands) |
| `make debug` | runs the CLI under `pdb` |
| `make clean` | removes `__pycache__` and `.mypy_cache` |
| `make lint` | `flake8` + `mypy` with the options required by the subject |
| `make lint-strict` | `flake8` + `mypy --strict` |

## Project structure

```text
.
├── data/                      # not versioned (corpus, datasets, index, outputs)
├── src/
│   ├── __init__.py
│   ├── __main__.py            # entry point: Fire(CommandLineInterface())
│   ├── cli.py                 # the six commands
│   ├── models.py              # the 8 Pydantic models
│   ├── chunker.py             # reading and chunking the corpus
│   ├── bm25.py                # tokenization, BM25 index, retrieval
│   ├── generator.py           # prompt building and answer generation
│   ├── cache.py               # answer cache (bonus)
│   └── evaluation.py          # IoU and recall@k
├── .flake8
├── .gitignore
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## System architecture

The code is split by role into seven modules in `src/`:

| Module | Role |
|---|---|
| `models.py` | The 8 pydantic models exchanged between the steps (`MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`, `MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) |
| `chunker.py` | Reads the corpus and cuts each file into chunks |
| `bm25.py` | Tokenization, building, saving and loading the BM25 index, retrieval |
| `generator.py` | Reads chunk texts, builds the prompt, loads Qwen and generates the answer |
| `evaluation.py` | IoU between two spans and recall@k |
| `cache.py` | Loads and saves the answer cache (a JSON file) and builds its keys (bonus) |
| `cli.py` | The Fire command line interface: it validates the inputs, orchestrates the other modules and handles errors |

Data flow, from raw documents to an answer:

```
data/raw/vllm-0.10.1/  (.py, .md, .txt files)
        │  read_folder → cut_python_file / cut_markdown_file          (chunker.py)
        ▼
18,668 chunks = list[MinimalSource] (file, start, end) + their texts
        │  split_words(text) + split_words(file path) → BM25Okapi    (bm25.py)
        ▼
data/processed/catalogue.pkl  (BM25 index, sources, texts)
        │  retrieve: split_words(question) − stop words → BM25 scores → top-k
        ▼
top-k MinimalSource ──► search / search_dataset ──► StudentSearchResults JSON
        │  read_chunk → build_prompt (≤ 20,000 characters) → generate  (generator.py)
        ▼
answer ──► answer / answer_dataset ──► StudentSearchResultsAndAnswer JSON

answer: data/processed/cache.json is checked first (bonus cache, see below)

evaluate: calculate_iou + calculate_recall (evaluation.py) on a search results file
```

A chunk is never copied into the output files: it is identified by a `MinimalSource`, which is the file path plus the first and last character indexes (the end index is excluded). The text is read back from the corpus only when the model needs it.

## Chunking strategy

Only `.py`, `.md` and `.txt` files are read (1,969 files, all UTF-8). Images, JSON, YAML and C++/CUDA files are skipped. Each file is cut into contiguous spans that cover the whole file, with no overlap and no gap. Two strategies are used:

- **Markdown and text**: a new chunk starts at every heading line (a line starting with `#`), except inside code fences (```` ``` ````), where a `#` is a comment, not a heading. Each chunk is therefore one section of the document.
- **Python**: a new chunk starts at every top-level `def `, `class ` or decorator line (`@`). A decorator stays attached to the function or class it decorates. Each chunk is therefore one top-level function or class, with the module header as the first chunk.

Both strategies end with the same step (`make_pairs`): a section longer than `--max_chunk_size` (2,000 characters by default, never more) is cut again at the last line break before the limit, or exactly at the limit if there is no line break. Empty spans are dropped. The whole corpus gives 18,668 chunks.

**Impact of chunk size.** Chunks that are too small lose their context (a function signature without its body, a heading without its paragraph), and the answer to a question gets split across several chunks. Chunks that are too large dilute the score of the relevant words in BM25, send more irrelevant text to the model, and lower the IoU with small reference spans. We measured 1,000, 1,500 and 2,000 characters: recall@5 stayed within a few points (no clear winner), so we kept the default, 2,000.

## Retrieval method

Retrieval is **lexical**: it compares words, not meanings. We use **BM25** (Okapi BM25), through the `rank-bm25` package.

**Tokenization** (`split_words`): the text is lowercased and cut into words with the regular expression `\w+`. For a `snake_case` name, both the full name and its parts are kept: `trust_remote_code` gives `trust_remote_code`, `trust`, `remote`, `code`. A question can then match the exact identifier, which is rare and therefore very discriminating, and also its parts. 70 of the 99 public code questions contain an underscore.

**Index**: each chunk is indexed with its words **plus the words of its file path** (for example `docs`, `features`, `lora`, `md`). The file name often states the topic of a chunk even when its text does not repeat it.

**Scoring**: for a question Q and a chunk D, BM25 adds up, for each word t of the question:

```
score(D, Q) = Σ IDF(t) · f(t, D) · (k1 + 1) / ( f(t, D) + k1 · (1 − b + b · |D| / avgdl) )
IDF(t)      = ln( (N − n(t) + 0.5) / (n(t) + 0.5) )
```

- `f(t, D)` is the number of times t appears in D, `|D|` the length of D in words, and `avgdl` the average chunk length (about 164 words, file path words included).
- `N` is the number of chunks and `n(t)` the number of chunks that contain t. A rare word gets a high IDF, and a word present everywhere, such as `the`, gets a low one. `rank-bm25` replaces a negative IDF by a small positive value.
- `k1 = 1.5` controls **saturation**: repeating a word 20 times does not make a chunk 20 times more relevant.
- `b = 0.75` controls **length normalization**: a long chunk naturally contains more words, so its counts are scaled down.

**TF-IDF vs BM25.** TF-IDF multiplies the term frequency by the IDF, so its score grows linearly with the number of occurrences and it does not correct for the length of the document. BM25 keeps the IDF idea but adds the saturation of the term frequency (`k1`) and the length normalization (`b`). It is the usual baseline for lexical search, which is why we chose it.

**Query processing** (`retrieve`): the question goes through `split_words`, then **stop words** (78 frequent English words such as `what`, `is`, `the`, `of`) are removed from the question only. The chunks keep all their words. BM25 scores all chunks, the k best are returned in decreasing order, and chunks with a score of 0 are dropped. An empty or nonsense query therefore returns an empty list instead of random chunks.

The index (the `BM25Okapi` object, the sources and the texts) is saved with `pickle`. `search_dataset` loads it once and reuses it for every question.

## Answer generation

`answer` and `answer_dataset` use **Qwen/Qwen3-0.6B** (the default model) with Hugging Face `transformers`, on CPU:

- **Context**: the texts of the retrieved chunks, numbered `[1]`, `[2]`… in rank order, followed by the question.
- **Token budget**: the passages are added one by one while their total stays under `MAX_CHARACTERS_FOR_CONTEXT = 20,000` characters. That is exactly 10 full chunks, so `--k 10` is never cut, and it is about 4,600 tokens, far below Qwen3-0.6B's context window of 40,960 tokens. A very large `--k` cannot overflow the model: the lowest-ranked passages are dropped.
- **Prompt** (system message): answer from the relevant passages and ignore the others; copy exact commands, endpoints, parameters or names; give complete commands with all their arguments; answer only "I don't know" if no passage relates to the question.
- **Generation**: chat template with `enable_thinking=False` (no reasoning block), greedy decoding (`do_sample=False`) so that the same question always gives the same answer, at most 200 new tokens, weights in float32.

## Performance analysis

### Recall@k

recall@k is the share of reference sources found among the k first retrieved chunks. A reference source counts as found when a retrieved chunk comes from the same file and overlaps it with an IoU (intersection over union of the two character spans) of at least 0.05. These are the final results, identical to the provided moulinette:

| Dataset | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|
| docs (public, 100 questions) | 0.64 | 0.82 | **0.83** | 0.89 |
| code (public, 99 questions) | 0.46 | 0.66 | **0.76** | 0.82 |
| docs (private, 100 questions) | 0.59 | 0.77 | **0.84** | 0.88 |
| code (private, 100 questions) | 0.40 | 0.62 | **0.68** | 0.74 |

The thresholds are 80% for docs and 50% for code at recall@5.

### How we got there

Each idea was tested alone and measured on the four datasets, and kept only if it helped (recall@5, docs public / code public / docs private / code private):

| Variant | Recall@5 | Kept? |
|---|---|---|
| First version (BM25, snake_case tokenizer) | 82 / 66 / 81 / 59 | — |
| Stop words removed from the question | 84 / 70 / 82 / 61 | ✅ |
| Stop words removed from the question **and** the chunks | 84 / 68 / 80 / 62 | ❌ worse on private docs |
| File path words added to each chunk | 83 / 73 / 83 / 67 | ✅ |
| **File path words + stop words removed from the question (final)** | **83 / 76 / 84 / 68** | ✅ |
| Other BM25 parameters (5 pairs of `k1` / `b`) | ±3 points, no consistent gain | ❌ kept 1.5 / 0.75 |
| Chunks of 1,000 or 1,500 characters | no consistent gain | ❌ kept 2,000 |

Example: with the final changes, the reference chunk of one question about the V1 architecture moved from rank 11 to rank 5.

Some reference spans are very short (5 characters for one question), so a 2,000-character chunk can never reach the 0.05 IoU threshold on them. 100% recall is therefore out of reach with this chunk size.

### Speed

Measured on a 4-core CPU with 7.8 GB of RAM and no GPU:

| Step | Time | Limit |
|---|---|---|
| `index` (whole corpus, 18,668 chunks) | about 7 s (32 s on the very first run of a fresh environment) | 300 s |
| `search_dataset`, 2 × 100 questions | about 11 s in total (5 s + 6 s in the exam script) | 90 s |
| Loading Qwen (once per command) | about 20–90 s, depending on free memory | — |
| One answer with 10 passages | about 20–40 s | — |
| The same `answer` again, from the cache | about 1 s of CPU, no model loading | — |

### Answer quality

On a sample of 5 private docs questions whose reference chunk was retrieved, the first prompt ("answer briefly") gave 4 satisfactory answers out of 5, and the final prompt 5 out of 5. In a rehearsal of the answer exam, the three answers were on point and grounded, with one small invented detail. Qwen3-0.6B is a very small model: it can still add a plausible detail that is not in the passages.

## Bonus: answer cache

Generating an answer takes 30 to 90 seconds (loading Qwen, then generating). Asking the same question twice should not cost that twice.

- **What is stored**: a JSON file, `data/processed/cache.json` by default (`--cache_path`), next to the index. It maps a key to the answer Qwen gave.
- **The key**: `make_key` joins `k` and the question, for example `"10 | What is vLLM?"`. `k` is part of the key because Qwen reads `k` passages: the same question with `--k 3` gets other passages, so possibly another answer. Since decoding is greedy, the same question with the same `k` always gives the same answer, so reusing it is safe.
- **When it is used**: `answer` checks the cache right after validating its inputs. If the key is there, it returns the stored answer immediately, without loading the index or the model. Otherwise it runs the full pipeline, then stores the new answer and saves the file.
- **When it is cleared**: `index` deletes the cache file right after saving a new index, because the chunks may have changed (for example with another `--max_chunk_size`). If indexing stops early, the old index and its cache are both kept.
- **Robustness**: a missing or corrupted cache file is read as an empty cache; a cache that cannot be written or deleted gives a message, never a traceback.

The cache is separate from the saved index: the pickle file is required by the mandatory part, while the cache stores the **results** of questions already asked.

Demo (same question twice):

```
$ time uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 10
Loading weights: 100%|██████████| 311/311 [00:36<00:00]
The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.
... 1:21.47 total

$ time uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 10
The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.
... 1.15s user ... 4.968 total

$ cat data/processed/cache.json
{
  "10 | What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?": "The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`."
}
```

The second run shows no "Loading weights" bar: the answer comes from the cache. Most of its wall-clock time was the machine reading Python libraries back from disk right after Qwen had filled the memory.

## Design decisions

- **BM25 rather than TF-IDF**: saturation and length normalization handle long code files and repeated identifiers better.
- **`rank-bm25` rather than a hand-written formula**: a mistake in a hand-written formula does not crash, it silently gives bad rankings. The package is small (only `numpy` as a dependency) and takes our token lists directly. The formula is still explained above.
- **Line-based Python chunking rather than `ast`**: the line loop gives character positions directly, works on any file even with syntax errors, and reuses the same re-cutting step as Markdown.
- **The full file path in the index**: it is as good as a shortened path and needs no hard-coded prefix. Words present in every path (`data`, `raw`, `vllm`) get an IDF close to zero and do not change the ranking.
- **Stop words removed from the question only**: the index does not change (no need to re-index), and removing them from the chunks too lowered recall on private docs.
- **Default BM25 parameters**: other values moved recall up or down by a few points depending on the dataset, which is noise rather than a real gain.
- **Lazy import of the generator**: `generator.py` imports `transformers` and `torch`, which take about 3.5 s to load. It is imported inside `answer` and `answer_dataset` only, so `index`, `search`, `search_dataset`, `evaluate` and cached answers do not pay that time (loading `cli.py` went from 3.5 s to 0.2 s, and the exam retrieval time from 18 s to 11 s).
- **Pickle for the index, loaded once per command**: loading takes about 0.4 s, so reloading it for each of 200 questions would cost more than a minute.
- **Qwen in float32**: on this CPU it was faster than bfloat16 (35 s vs 66 s for one answer with 10 passages).
- **Greedy decoding**: with sampling, the same question sometimes got "I don't know", even when the answer was in the passages. Greedy decoding also makes the answers reproducible.
- **10 passages for the model**: 5 passages gave answers as good and faster, but the exam picks questions whose reference chunk is in the **top 10**, and a chunk at rank 7 would be lost.
- **A 20,000-character context budget**: it guarantees that any `--k` stays far below the model's window, and it never changes the default `--k 10`. A larger budget would be slower, use more memory and add noise for a small model.
- **No traceback**: every input is validated (`k` must be a positive integer, the question must be a string, `--max_chunk_size` between 1 and 2,000), and missing, unreadable or malformed files (dataset, index, chunk) give an error message instead of a crash. In `answer_dataset`, a chunk whose file has disappeared is skipped, so one missing file does not stop a long run.

## Challenges faced

- **Thin recall margin**: the first version reached 81% recall@5 on private docs, just above the 80% threshold. We measured several ideas one at a time and kept the two that helped (see the table above).
- **Lexical limits**: a vague question such as "What is vLLM?" keeps only the word `vllm` after removing stop words, and that word is everywhere, so BM25 returns test files instead of the introduction. Semantic retrieval would handle this better.
- **"I don't know" answers**: a strict prompt ("answer only from the context") made Qwen give up even when the right chunk was at rank 4. A softer prompt fixed it.
- **Truncated answers**: Qwen answered `lm_eval` instead of the full `lm_eval --model vllm …` command, which was in the first passage. One sentence in the prompt asking for complete commands fixed it.
- **A silent chat-template bug**: message keys written `"role:"` instead of `"role"` were ignored by the chat template without any error, so the model received an empty prompt. Printing the rendered template revealed it.
- **Limited memory**: Qwen in float32 takes about 2.4 GB of RAM. Running it next to other memory-hungry programs on a 7.8 GB machine crashed the session, so the model is loaded only once per command, and the answer tests were run one at a time with the other programs closed.
- **Limited disk quota**: the virtual environment and the Hugging Face cache were moved to a larger local disk with the `UV_PROJECT_ENVIRONMENT` and `HF_HOME` environment variables.

**If we had more time**: hybrid retrieval (BM25 + embeddings), keeping the parent heading in each Markdown sub-chunk, counting the context budget in real tokens instead of characters, and keeping the model loaded between questions (an HTTP API) instead of reloading it for each `answer` call.

## Example usage

```bash
# 1. Build the index
$ uv run python -m src index
100%|██████████| 18668/18668 [00:01<00:00, 16121.03it/s]
Ingestion complete! Indices saved under data/processed/catalogue.pkl

# 2. Search one question (top 10 chunks)
$ uv run python -m src search "How to configure OpenAI server?" --k 10
question_id='…' question='How to configure OpenAI server?' retrieved_sources=[MinimalSource(file_path='data/raw/vllm-0.10.1/docs/deployment/frameworks/dstack.md', first_character_index=1983, last_character_index=3170), …]

# 3. Search a whole dataset, then measure recall
$ uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results/UnansweredQuestions
Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json

$ uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
recall@1: 0.64
recall@3: 0.82
recall@5: 0.83
recall@10: 0.89

# 4. Answer one question with Qwen
$ uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 10
The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.

# 5. Answer every question of a search results file
$ uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
100%|██████████| 100/100 [...]
Saved student_search_results_and_answer to data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public.json

# Degenerate inputs give a message, never a traceback
$ uv run python -m src answer "What is vLLM?" --k 0
Error: k must be a positive integer, got 0
```

## Resources

- P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020: <https://arxiv.org/abs/2005.11401>
- S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval, 2009.
- C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008 (chapter 6: term weighting and TF-IDF): <https://nlp.stanford.edu/IR-book/>
- `rank-bm25`: <https://github.com/dorianbrown/rank_bm25>
- Qwen3-0.6B model card: <https://huggingface.co/Qwen/Qwen3-0.6B>
- Hugging Face Transformers, chat templates and text generation: <https://huggingface.co/docs/transformers>
- vLLM documentation: <https://docs.vllm.ai>
- Pydantic: <https://docs.pydantic.dev> · Python Fire: <https://github.com/google/python-fire> · uv: <https://docs.astral.sh/uv/> · tqdm: <https://tqdm.github.io>

### AI usage

An AI assistant (Claude, by Anthropic) was used as a **tutor**, for:

- **Learning**: explaining the concepts (RAG, chunking, BM25 and TF-IDF, IoU and recall@k, tokens, chat templates, greedy decoding vs sampling), Python notions and error messages.
- **Guidance and review**: the code in `src/` was written by the student. The assistant asked guiding questions, gave hints and reviewed the code by pointing out bugs and edge cases as questions.
- **Measurements**: the assistant ran the experiments reported in the performance analysis (retrieval variants, prompt comparisons, timings) with the project's own functions, and helped reproduce the exam conditions.
- **Writing**: the assistant reviewed and sometimes rephrased the docstrings written by the student, and drafted this README from the actual code and measured results. The README was then reviewed with the student.
