# Methodology implementation guarantees

This document summarizes the invariants enforced by the HDRAG pipeline and the metadata that connects every reported artifact to its source inputs and experiment configuration.

## Data and preprocessing

- Review preprocessing removes emoji and invisible characters, normalizes whitespace, validates labels, filters content-free and non-English records, and performs post-cleaning deduplication.
- Historical reviews cannot exceed the configured historical cutoff.
- Every test review must belong to exactly one configured temporal iteration and cannot exceed the test end date.
- Update logs are loaded from explicit source files, validated, deduplicated, and counted in the frozen-data manifest.
- The freeze stage records file hashes, counts, exclusions, overlap checks, preprocessing statistics, temporal boundaries, and the active evidence status.

## Annotation protocol

- Requirement informativeness and requirement category are audited separately.
- Category agreement is calculated only for reviews marked positive by both annotators.
- Disagreements require an explicit adjudication status.
- Semantic user-story consistency uses the independently configured annotation model and requires a non-empty explanation.

## Knowledge construction

- Review, user-story, and update-log entities preserve their structured attributes.
- Base relations use the declared `extracted_from`, `classified_as`, and `correspondence_with` directions.
- Hierarchies use UMAP reduction and Gaussian mixture clustering with deterministic seeds.
- A valid single-component cluster produces one summary; parent-only repetition terminates hierarchy growth.
- Relation aggregation creates explicit relation context and does not duplicate identity edges.
- Static knowledge signatures include frozen input hashes, hierarchy configuration, embedding settings, model resolution, and relevant source files.

## Temporal dynamic knowledge

- Feedback is written only after an iteration completes.
- Feedback from iteration *t* first becomes visible in iteration *t + 1*.
- Iterations are applied once and in increasing order.
- Capacity eviction operates on complete review/story records in FIFO order.
- The final post-evaluation update is recorded separately from the evaluated iterations.

## Retrieval and context construction

- Original RAG uses independent top-k retrieval over historical chunks.
- Hierarchical RAG and HDRAG use the n-ary lowest-common-ancestor path.
- Dynamic retrieval combines time, semantic similarity, and requirement type through configured gate weights.
- Relation evidence is represented by explicit, capped context items.
- Context categories are mutually exclusive and selected with deterministic priority.
- Every dropped item receives a recorded reason.
- Final context is constrained by both item count and tokenizer-based token budget.
- The no-human-feedback path is equivalent to the hierarchical static path when the dynamic store is empty.

## Evaluation and reporting

- End-to-end requirement identification, three-class categorization, and user-story semantic similarity are computed from per-review predictions.
- Retrieval-stage statistics are derived from direct-stage traces; final-context composition is derived from mutually exclusive selected-item categories.
- Low-similarity analysis distinguishes fixed historical knowledge from knowledge available at each temporal iteration.
- Paired bootstrap comparisons preserve review pairing, run identity, temporal iteration, and ground-truth class strata.
- Multiple-testing behavior is explicit in configuration and output metadata.
- Resource summaries use recorded token usage, wall time, and knowledge-construction usage.

## Artifact provenance

- Experiment, baseline, and analysis outputs carry an evidence status and deterministic signature.
- Prediction and metric hashes are stored in adjacent metadata.
- Experiment metadata records the resolved model ID and endpoint fingerprint.
- Reporting commands reject missing metadata, mismatched signatures, and modified artifacts.

## Verification

```bash
pytest
python -m compileall -q src tests
```
