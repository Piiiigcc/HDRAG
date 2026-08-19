# Private data-integration contract

The repository does not contain source workbooks or dataset-derived metadata. An authorized YAML file outside version control binds private source fields to the canonical fields used by the HDRAG pipeline.

## Required private configuration

The `data` section must define local paths for historical reviews, evaluation reviews, and historical update logs. Evaluation-period update logs are included when they are part of the authorized study inputs.

The same section must define the historical cutoff, evaluation end, ordered temporal iterations, verified record counts, and source-column mappings. `project.evidence_status` must identify formally observed runs, and `validation.api_check_review` must contain text approved for endpoint verification.

## Review-field mapping

`data.source_columns.review` maps private source fields to these canonical keys:

| Canonical key | Pipeline meaning |
| --- | --- |
| `date` | Review timestamp |
| `author` | Reviewer identifier |
| `star` | Rating value |
| `title` | Review title |
| `comment` | Review text |
| `has_requirement_label` | Gold requirement-presence label |
| `requirement_category_label` | Gold requirement category |
| `who` | Gold user-story actor |
| `what` | Gold user-story action or need |
| `why` | Gold user-story rationale |
| `user_story` | Gold complete user story |

Historical reviews cannot exceed the configured cutoff. Every evaluation review must belong to exactly one configured temporal iteration and cannot exceed the configured evaluation end.

## Update-log mapping

`data.source_columns.update_log` maps private source fields to these canonical keys:

| Canonical key | Pipeline meaning |
| --- | --- |
| `code` | Release identifier |
| `date` | Release timestamp |
| `logs` | Release-log text |
| `requirement_category_label` | Requirement category |

The freeze stage validates field mappings, labels, temporal boundaries, record totals, exclusions, and overlaps before writing immutable local artifacts and their SHA-256 manifest.

## Annotation-protocol audit input

The agreement audit accepts exactly two independent rows per `review_id` with these fields:

| Field | Meaning |
| --- | --- |
| `review_id` | Review identifier |
| `annotator_id` | Independent rater identifier |
| `has_requirement` | Requirement-presence judgment |
| `requirement_category` | Category judgment for jointly positive reviews |
| `resolution_status` | Adjudication status for disagreements |

The audit calculates nominal Krippendorff's alpha separately for requirement informativeness and requirement category, and writes unresolved disagreements to the audit artifact.
