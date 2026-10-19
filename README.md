# HDRAG

Hierarchical Dynamic Retrieval-Augmented Generation for requirement identification,
three-label classification, and structured user-story generation from online reviews.

Version: **0.3.0**.

## Install and configure

Use Python 3.11 or newer:

```sh
python -m venv .venv
.venv/bin/python -m pip install -e '.[all,dev]'
.venv/bin/python scripts/create_local_config.py
```

`configs/default.yaml` contains method and model settings only. The generated
`configs/experiment.local.yaml` is private and ignored by Git. Fill its data paths,
source-column mappings, verified counts, chronological boundaries, application name,
endpoint settings, access dates, and required operational settings. Credentials belong
in environment variables. See [data/README.md](data/README.md) for the canonical schema.

Set `HDRAG_PRIVATE_CONFIG` to the private configuration path, or pass it with `--config`.
Private configuration overlays the public method defaults.

```sh
export HDRAG_PRIVATE_CONFIG=configs/experiment.local.yaml
.venv/bin/hdrag validate --formal
.venv/bin/hdrag freeze-data
.venv/bin/hdrag build-kb
.venv/bin/hdrag run-matrix
```

## Methods

| Method | Knowledge and retrieval |
| --- | --- |
| Structured Prompt | Shared task instructions and output schema; no retrieved context |
| Original RAG | Frozen historical text chunks and dense top-k retrieval |
| Static RAG | Frozen historical foundation entities only |
| RAPTOR | Independent recursive soft clustering, summaries, and collapsed-tree retrieval |
| Hierarchical RAG | Frozen historical foundation and hierarchy context |
| Dynamic RAG | Historical foundation and verified prior-iteration foundation entities |
| HDRAG | Historical hierarchy, prior-iteration knowledge, anchoring, LCA, and relations |

The matrix uses three independent inference runs. TF-IDF/SVM and BERT baselines
are available through `supervised --baseline all`. Inference predicts requirement
presence, the final category, and one user story jointly. Formal what-component
evaluation uses the same ground-truth-positive review set, with zero for missed or
invalid outputs. Forced generation is disabled in the formal method profile.

Sampling parameters are sent explicitly. An endpoint that rejects the requested
parameters returns an error; the adapter never silently retries with different
sampling settings. Native original GPT-5 endpoints reject these sampling controls;
validation reports that incompatibility before a request. A private endpoint must
support the declared controls to run this strict profile. See the official
[parameter compatibility guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.2).
Input/output counts use complete provider-reported usage.
Missing usage is not converted into zero. Knowledge construction is separate.

## Analyses

```sh
.venv/bin/hdrag similarity
.venv/bin/hdrag interval-analysis
.venv/bin/hdrag retrieval-stages
.venv/bin/hdrag bootstrap
.venv/bin/hdrag correction-resources
.venv/bin/hdrag summarize-results
.venv/bin/hdrag gate-sensitivity
.venv/bin/hdrag plots
```

The analysis pool contains historical reviews and all reviews from completed prior
iterations, independently of the dynamic FIFO window. It excludes current and
future iterations. One prior-review interval is shared across methods and runs.
Review similarity uses all-mpnet-base-v2; retrieval uses BGE-M3.

Bootstrap replicates sample unique review IDs within iteration-by-true-label strata.
A replicate shares its review sample across both methods and the three fixed runs.
Metrics are recomputed per run before averaging paired differences; run IDs are
not resampled. Exports contain percentile confidence intervals and unadjusted
two-sided doubled add-one sign-tail p-values. The exact formula appears in
[METHODOLOGY_ALIGNMENT.md](METHODOLOGY_ALIGNMENT.md).

`human-assessment-prepare` produces blinded outputs, a separate private key, and
empty rating sheets. Two evaluators supply the ratings. `human-assessment-summary`
computes review-level two-rater means, sample deviations, individual-rating
proportions, and linearly weighted Cohen's kappa.

## Public content boundary

The public tree contains source code, method settings, documentation, and tests
with artificial fixtures. Source records, reference annotations, reviewer identities,
private source fields, dataset counts, temporal splits, predictions, human ratings,
retrieval traces, resource logs, result tables, model artifacts, credentials,
private endpoint addresses, and local-machine information stay outside Git.

Runtime artifacts are written to ignored local directories. Artifact hashes and run
signatures bind analysis exports to their local prediction inputs. No experimental
observations or reported performance values are embedded in the implementation.

Before publishing:

```sh
.venv/bin/python -m pytest
.venv/bin/python scripts/audit_public_tree.py --staged
.venv/bin/python scripts/verify_release.py
```

The publication audit restricts file paths to an explicit source-only inventory and
checks text for credential signatures, private keys, and personal filesystem paths.
`MANIFEST.sha256` records the release inventory.
