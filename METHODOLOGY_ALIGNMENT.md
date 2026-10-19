# Method and analysis contract

## Knowledge construction

BGE-M3 produces L2-normalized, 1,024-dimensional CLS embeddings, retaining a maximum
sequence length of 8,192 tokens. Retrieval uses dense vectors. UMAP coordinates
are used only for clustering.

Groups are sorted by base type and indexed from zero. Groups with fewer than 20
entities are skipped. UMAP uses cosine distance, two dimensions,
`n_neighbors=min(15,n-1)`, `min_dist=0.1`, and seed `42+100*layer+group_index`.
Full-covariance GMM candidates range from one to `min(50,floor(n/10))`, with five
initializations and covariance regularization `1e-6`. Failed, nonconverged, or
nonfinite candidates are excluded. Hard posterior-maximum assignments must give
each component at least ten members, except the one-component candidate. Minimum
BIC wins; ties favor fewer components. Selected one-component groups are not
aggregated. Historical and dynamic aggregation depths are at most three and two.
Relations require supporting child relations; three or more supports trigger an
LLM-generated relation description.

RAPTOR has a separate frozen index, global/local UMAP-GMM soft memberships, target
reduction dimension ten, recursive summaries, and collapsed-tree retrieval. Its
historical leaves and annotation fields match the declared foundation inputs.
Additional operational defaults are explicit under `raptor` in the configuration.

## Retrieval and updating

Historical foundation retrieval uses cosine threshold `0.70` and top five. The
dynamic gate uses time/similarity/type weights `0.30/0.50/0.20`, temporal half-life
90 days, threshold `0.60`, and top five. Similarity is `(cosine+1)/2`; type proximity
is `1/(1+distance)`. Same-type historical anchors require cosine `0.70`.
Unanchored dynamic candidates can remain in context but do not seed expansion.

Within each base-type group, historical seeds and accepted anchors participate in
joint LCA tracing. Immediate parents provide fallback context. Anchors and hierarchy
items share a cap of five; relations have a cap of three. Deduplicated serialized
context has at most fifteen items and 1,500 tokens, excluding instructions and the
input review.

Feedback becomes visible only in the next iteration. FIFO capacity is 1,000 verified
review records with their user stories; eviction removes complete records and
regenerates the retained dynamic hierarchy. The historical index remains frozen.
Evaluation-period version logs are not dynamic feedback.

## Metrics and bootstrap

Identification uses positive-class binary metrics. Classification uses end-to-end
macro metrics over `none`, `functional`, and `non-functional`. What-component
cosine uses all ground-truth-positive reviews, all-mpnet-base-v2 mean pooling,
dimension 768, maximum length 384, and zero for missed/invalid outputs.
Across-run standard deviations use `ddof=1`.

Each of 10,000 bootstrap replicates samples review IDs with replacement inside
iteration-by-ground-truth-label strata, preserving sizes. One review vector is
shared across paired methods and all three recorded runs. Metric differences are
recomputed per run and averaged. Runs are fixed. Comparisons are HDRAG minus
Hierarchical RAG, HDRAG minus Dynamic RAG, and Hierarchical RAG minus Static RAG.
Percentile confidence limits are the 2.5th and 97.5th percentiles. With `B`
replicates and differences `d`, the unadjusted two-sided tail calculation is:

```text
p_lower = (1 + count(d <= 0)) / (B + 1)
p_upper = (1 + count(d >= 0)) / (B + 1)
p_two_sided = min(1, 2 * min(p_lower, p_upper))
```

Observed table cells and target p-values are not inputs to this calculation.

## Prior-review and human analyses

Prior-review similarity encodes preprocessed review content only. Candidates are
frozen historical reviews plus all completed prior-iteration reviews, independently
of FIFO eviction. Current/future iterations, user stories, categories, summaries,
and version logs are excluded. Mutually exclusive intervals are `<0.80`,
`[0.80,0.85)`, `[0.85,0.90)`, `[0.90,0.95)`, and `>=0.95`. Each method and run shares
the interval assignment; interval metrics are recomputed within each run.

Human assessment fixes one run before stratified sampling by iteration and positive
category. Two evaluators independently rate blinded outputs on correctness/faithfulness,
coverage, and actionability using scores zero to two. Means and sample deviations
use per-review two-rater averages; distributions use individual ratings; linearly
weighted kappa uses paired outputs pooled across methods. Missing ratings are not
imputed.

## Resource and configuration accounting

Input/output usage records full provider-reported request tokens. Input includes
instructions, the target review, and retrieved context. Missing, negative, nonfinite,
or fractional token counts prevent aggregation. Each run is normalized to 1,000
reviews before averaging across runs. Inference seconds sum recorded request
elapsed time. Construction and dynamic maintenance are separate stages. Label
corrections count unique identification/category errors, divided by evaluated reviews.

Task inference requests temperature `0.2`, top-p `1.0`, and maximum output length
4,096; aggregation requests temperature `0.1`. Sampling controls are explicit in
each request. Provider rejection never triggers automatic parameter changes.
Dataset-specific bindings and operational settings are supplied privately.
