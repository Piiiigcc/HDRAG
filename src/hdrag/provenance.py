from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .utils import file_sha256, read_json


_DISALLOWED_PATH_MARKERS = {"inferred", "not_observed", "synthetic", "mock"}
_OBSERVED_STATUSES = {"OBSERVED", "OBSERVED_PILOT", "OBSERVED_PROJECT_RUN", "OBSERVED_FORMAL"}
_FORMAL_STATUSES = {"OBSERVED_FORMAL"}


def assert_observed_artifacts(
    paths: Iterable[str | Path],
    allowed_statuses: set[str] | None = None,
) -> None:
    """Fail closed unless every artifact has an explicitly allowed evidence status."""
    allowed = {value.upper() for value in (allowed_statuses or _FORMAL_STATUSES)}
    rejected: list[str] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        rendered = str(path).casefold()
        if any(marker in rendered for marker in _DISALLOWED_PATH_MARKERS):
            rejected.append(f"{path} (path indicates non-observed evidence)")
            continue
        metadata_found = False
        for metadata_name in (
            "run_metadata.json",
            "inference_metadata.json",
            "selection.json",
            "training_metadata.json",
        ):
            metadata_path = path.parent / metadata_name
            if not metadata_path.exists():
                continue
            metadata_found = True
            metadata = read_json(metadata_path)
            status = metadata.get("evidence_status")
            normalized = str(status or "MISSING").upper()
            if normalized not in allowed:
                rejected.append(
                    f"{path} (evidence_status={normalized}; allowed={sorted(allowed)})"
                )
                break
            signature = metadata.get("experiment_signature") or metadata.get("baseline_signature")
            if not signature:
                rejected.append(f"{path} (missing experiment/baseline signature)")
                break
            if metadata_name == "run_metadata.json":
                required = {"model", "method", "run", "resolved_model_id", "endpoint_fingerprint"}
                missing = sorted(key for key in required if metadata.get(key) in {None, ""})
                if missing:
                    rejected.append(f"{path} (incomplete formal run metadata: {missing})")
                    break
            artifact_hashes = metadata.get("artifact_sha256")
            expected_hash = artifact_hashes.get(path.name) if isinstance(artifact_hashes, dict) else None
            if not expected_hash:
                rejected.append(f"{path} (missing artifact SHA-256 binding)")
            elif file_sha256(path) != expected_hash:
                rejected.append(f"{path} (artifact SHA-256 does not match metadata)")
            break
        if not metadata_found:
            rejected.append(f"{path} (missing evidence metadata)")
    if rejected:
        raise ValueError(
            "Non-observed or unverified artifacts cannot be used for empirical tables, costs, or confirmatory tests: "
            + "; ".join(rejected)
        )


def normalize_evidence_status(value: object) -> str:
    status = str(value or "UNSPECIFIED").strip().upper()
    if status not in _OBSERVED_STATUSES | {"SYNTHETIC", "PLANNING", "UNSPECIFIED"}:
        raise ValueError(f"Unsupported evidence_status: {status}")
    return status
