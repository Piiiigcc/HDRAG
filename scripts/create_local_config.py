"""Create a private configuration template without reading private input."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from hdrag.data import REVIEW_FIELDS, UPDATE_LOG_FIELDS
parser = argparse.ArgumentParser()
parser.add_argument("--output", default="configs/experiment.local.yaml")
args = parser.parse_args()
target = Path(args.output)
if target.exists():
    raise SystemExit(f"Refusing to overwrite existing config: {target}")
root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "configs/default.yaml").read_text())
config["project"]["evidence_status"] = "REQUIRED"
config["data"] = {
    "historical_reviews": "REQUIRED", "test_reviews": "REQUIRED",
    "historical_update_logs": "REQUIRED", "test_update_logs": None,
    "historical_cutoff": "REQUIRED", "test_end": "REQUIRED", "iterations": [],
    "verified_counts": {key: None for key in ["historical_reviews", "test_reviews", "test_positive",
        "test_negative", "historical_logs_raw", "historical_logs_usable", "test_logs"]},
    "source_columns": {"review": {field: "REQUIRED" for field in REVIEW_FIELDS},
                       "update_log": {field: "REQUIRED" for field in UPDATE_LOG_FIELDS}},
}
config["prompts"] = {"application_name": None}
config["validation"] = {"api_check_review": "REQUIRED"}
for model in config["llm"]["models"].values():
    model["access_date"] = "REQUIRED"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("# Private: fill all REQUIRED fields; never commit this file.\n" + yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
print(target)
