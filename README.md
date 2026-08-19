# HDRAG: Hierarchical Dynamic Retrieval-Augmented Generation

HDRAG is a research implementation for identifying latent software requirements in user reviews and converting them into structured user stories. It combines hierarchical retrieval over historical knowledge with an iteration-aware dynamic knowledge base built from validated feedback.

The repository contains the data-processing, knowledge-construction, inference, baseline, evaluation, and statistical-analysis code used by the project.

## Data confidentiality

Restricted datasets and dataset-derived metadata are not included in this repository. The public tree contains no source records, record totals, temporal boundaries, source field names, provider addresses, credentials, frozen datasets, checkpoints, or generated results.

Dataset bindings are supplied through a private YAML file that remains outside version control. The configuration loader merges that file over [`configs/default.yaml`](configs/default.yaml), which contains only method, model, and analysis settings. Dataset formats and model artifacts are also excluded by [`.gitignore`](.gitignore).

## Highlights

- Builds a typed knowledge graph from historical reviews, user stories, and software update logs.
- Constructs multi-level static and dynamic hierarchies with UMAP, Gaussian mixture clustering, and LLM-generated summaries.
- Retrieves direct evidence, hierarchy paths, lowest common ancestors, relation context, and prior-iteration feedback under explicit item and token budgets.
- Supports Structured Prompting, Original RAG, Hierarchical RAG, Dynamic RAG, HDRAG, and the no-human-feedback ablation.
- Evaluates GPT-5, GPT-5 mini, Qwen3-32B, and Qwen3-14B through OpenAI and OpenAI-compatible APIs.
- Includes TF-IDF/linear-SVM and BERT supervised baselines.
- Produces classification, user-story similarity, retrieval, measured resource usage, sensitivity, agreement, and paired-bootstrap analyses.
- Records configuration signatures, environment metadata, source hashes, artifact hashes, and model endpoint fingerprints for reproducibility.

## Repository layout

```text
configs/default.yaml     Public method and analysis settings
data/README.md           Private data-integration contract
scripts/                 Command-line wrappers
src/hdrag/               HDRAG implementation
tests/                   Algorithm verification suite
METHODOLOGY_ALIGNMENT.md Method invariants and artifact guarantees
```

Generated data and runtime artifacts are written to ignored directories:

```text
data/frozen/
cache/
checkpoints/
outputs/
```

## Requirements

- Python 3.11 or newer
- API access for the configured language models
- Authorized local review and update-log workbooks
- A private configuration conforming to [data/README.md](data/README.md)

The full experiment matrix also requires PyTorch, Transformers, Sentence Transformers, and UMAP.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[all,dev]'
```

Install the core analysis dependencies with `pip install -e .`, or select individual extras with `.[embeddings]`, `.[llm]`, `.[bert]`, and `.[dev]`.

## Private configuration

Set `HDRAG_PRIVATE_CONFIG` to the absolute path of the authorized YAML configuration before running the pipeline. The private file supplies the evidence declaration, local source paths, source-column mappings, temporal boundaries, iteration definitions, and verified record counts. None of those values are stored in the public configuration.

Credentials and provider addresses are read from environment variables. The configured adapters use `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `QWEN_API_KEY`, and `QWEN_BASE_URL`. Model identifiers can be overridden with `GPT5_MODEL_ID`, `GPT5_MINI_MODEL_ID`, `QWEN3_32B_MODEL_ID`, and `QWEN3_14B_MODEL_ID`.

## Running the pipeline

Validate the authorized configuration, local inputs, dependencies, and API access:

```bash
hdrag --config "$HDRAG_PRIVATE_CONFIG" validate --formal
hdrag --config "$HDRAG_PRIVATE_CONFIG" api-check
hdrag --config "$HDRAG_PRIVATE_CONFIG" freeze-data
```

Build the static knowledge base and run the LLM experiment matrix:

```bash
hdrag --config "$HDRAG_PRIVATE_CONFIG" build-kb
hdrag --config "$HDRAG_PRIVATE_CONFIG" run-matrix
```

Run one declared model and method combination:

```bash
hdrag --config "$HDRAG_PRIVATE_CONFIG" run \
  --model qwen3_32b \
  --method hdrag \
  --run 1
```

Run the ablations, supervised baselines, and analyses:

```bash
hdrag --config "$HDRAG_PRIVATE_CONFIG" human-loop-off
hdrag --config "$HDRAG_PRIVATE_CONFIG" gate-sensitivity
hdrag --config "$HDRAG_PRIVATE_CONFIG" supervised --baseline all
hdrag --config "$HDRAG_PRIVATE_CONFIG" similarity
hdrag --config "$HDRAG_PRIVATE_CONFIG" low-similarity
hdrag --config "$HDRAG_PRIVATE_CONFIG" duplicate-sensitivity
hdrag --config "$HDRAG_PRIVATE_CONFIG" retrieval-summary
hdrag --config "$HDRAG_PRIVATE_CONFIG" retrieval-stages
hdrag --config "$HDRAG_PRIVATE_CONFIG" bootstrap
hdrag --config "$HDRAG_PRIVATE_CONFIG" cost
hdrag --config "$HDRAG_PRIVATE_CONFIG" summarize-results
hdrag --config "$HDRAG_PRIVATE_CONFIG" plots
```

Use `hdrag --help` and `hdrag <command> --help` for the complete command reference. Files under `scripts/` provide equivalent Python entry points for scheduled jobs and established workflows.

## Experiment methods

| Method | Knowledge source | Retrieval behavior |
| --- | --- | --- |
| `structured_prompt` | None | Structured task instructions without retrieved context |
| `original_rag` | Historical chunks | Independent top-k dense retrieval |
| `hierarchical_rag` | Static knowledge graph | Foundation retrieval plus hierarchy expansion |
| `dynamic_rag` | Dynamic knowledge graph | Gated retrieval over validated prior-iteration feedback |
| `hdrag` | Static and dynamic knowledge graphs | Joint direct, hierarchy, relation, and feedback context |
| `hdrag_no_human_feedback` | Static knowledge graph | HDRAG ablation with the dynamic store disabled |

Dynamic feedback generated in iteration *t* becomes available only in iteration *t + 1*. The store applies updates in chronological order and evicts complete review/story records when its configured capacity is reached.

## Outputs and traceability

Each experiment run writes predictions, aggregate metrics, usage records, and `run_metadata.json` under:

```text
outputs/experiments/<model>/<method>/run_<n>/
```

The metadata binds every result to frozen input hashes, the code and configuration signature, the resolved model ID, the endpoint fingerprint, the environment, and output hashes. Reporting and confirmatory analysis commands verify those bindings before consuming prediction files.

Analysis outputs are written to `outputs/analysis/`, including retrieval-stage tables, low-similarity subsets, bootstrap comparisons, gate sensitivity, cost efficiency, and publication figures.

## Annotation audits

Inter-annotator agreement and adjudication are available as standalone commands:

```bash
hdrag --config "$HDRAG_PRIVATE_CONFIG" agreement --input "$RATINGS_FILE"
hdrag --config "$HDRAG_PRIVATE_CONFIG" audit-annotations --input "$RATINGS_FILE"
hdrag --config "$HDRAG_PRIVATE_CONFIG" adjudicate-stories \
  --input "$STORY_PAIRS_FILE" \
  --model qwen3_32b
```

The annotation contract is documented in [data/README.md](data/README.md).

## Verification

```bash
pytest
python -m compileall -q src tests
```

The verification suite covers preprocessing, temporal data handling, prompt construction, retrieval behavior, dynamic knowledge alignment, metrics, agreement, concurrency, provenance, and paired stratified bootstrap logic.

## Reproducibility

- Random seeds are defined in configuration and recorded with each run.
- Data freezing records source hashes, record counts, exclusions, preprocessing statistics, and temporal boundaries.
- Cached LLM responses are keyed by resolved model, endpoint, purpose, prompts, and record identifier.
- Knowledge and baseline artifacts are reused only when their signatures match the active inputs and configuration.
- Final retrieval context is capped by both item count and tokenizer-based token budget.
- Reporting rejects artifacts without formal evidence metadata, deterministic signatures, and matching hashes.

See [METHODOLOGY_ALIGNMENT.md](METHODOLOGY_ALIGNMENT.md) for the implementation invariants enforced by the pipeline.
