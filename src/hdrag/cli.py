from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .agreement import agreement_report, formal_annotation_audit
from .annotation import adjudicate_user_story_consistency
from .analysis import (
    compute_similarity_audit,
    evaluate_low_similarity_subsets,
    exact_duplicate_sensitivity,
    summarize_retrieval,
    summarize_retrieval_stages,
    manuscript_retrieval_tables,
)
from .baselines import run_bert_baselines, run_svm_baselines
from .bootstrap import run_confirmatory_bootstrap
from .config import Config, load_config
from .costs import summarize_cost_efficiency
from .data import freeze_data, load_frozen_data
from .gate import run_gate_sensitivity, summarize_gate_sensitivity
from .knowledge import build_static_knowledge, knowledge_directory
from .pipeline import run_experiment, run_human_loop_off_matrix, run_matrix
from .plots import create_publication_figures
from .runtime import estimate_runtime
from .revision_analysis import (run_interval_analysis, prepare_human_assessment,
                                summarize_human_assessment, run_correction_resource_analysis)
from .reporting import assert_paired_review_ids, summarize_result_tables
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json
from .validation import check_api_endpoints, validate_project


def _paths(patterns: Iterable[str]) -> list[Path]:
    result: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        result.extend(Path(match) for match in matches)
    unique = sorted(set(path.resolve() for path in result if path.is_file()))
    if not unique:
        raise FileNotFoundError(f"No files matched: {list(patterns)}")
    return unique


def _default_predictions(config: Config) -> list[Path]:
    root = config.path("project", "output_root")
    return sorted(root.glob("experiments/*/*/run_*/predictions.csv"))


def _default_metrics(config: Config) -> list[Path]:
    root = config.path("project", "output_root")
    return sorted(root.glob("experiments/*/*/run_*/metrics.csv")) + sorted(root.glob("baselines/*/seed_*/metrics.csv"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproducible HDRAG revision experiment pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--formal", action="store_true")
    subparsers.add_parser("api-check")
    subparsers.add_parser("freeze-data")
    build = subparsers.add_parser("build-kb")
    build.add_argument("--force", action="store_true")
    run = subparsers.add_parser("run")
    run.add_argument("--model", required=True)
    run.add_argument("--method", required=True)
    run.add_argument("--run", type=int, required=True)
    run.add_argument("--force", action="store_true")
    matrix = subparsers.add_parser("run-matrix")
    matrix.add_argument("--force", action="store_true")
    human_off = subparsers.add_parser("human-loop-off")
    human_off.add_argument("--force", action="store_true")
    gate = subparsers.add_parser("gate-sensitivity")
    gate.add_argument("--force", action="store_true")
    supervised = subparsers.add_parser("supervised")
    supervised.add_argument("--baseline", choices=["svm", "bert", "all"], default="all")
    supervised.add_argument("--force", action="store_true")
    subparsers.add_parser("similarity")
    for name in ["interval-analysis", "human-assessment-prepare", "correction-resources"]:
        item = subparsers.add_parser(name)
        item.add_argument("--predictions", nargs="*", default=[])
    human_ratings = subparsers.add_parser("human-assessment-summary")
    human_ratings.add_argument("--ratings", required=True)
    human_ratings.add_argument("--key", required=True)
    human_ratings.add_argument("--output", default="outputs/human_assessment")
    for name in ["low-similarity", "bootstrap", "cost", "plots", "retrieval-summary", "retrieval-stages", "duplicate-sensitivity"]:
        item = subparsers.add_parser(name)
        item.add_argument("--predictions", nargs="*", default=[])
    summarize = subparsers.add_parser("summarize-results")
    summarize.add_argument("--metrics", nargs="*", default=[])
    summarize.add_argument("--predictions", nargs="*", default=[])
    agreement = subparsers.add_parser("agreement")
    agreement.add_argument("--input", required=True)
    agreement.add_argument("--output", default="outputs/analysis/inter_annotator_agreement.json")
    annotation_audit = subparsers.add_parser("audit-annotations")
    annotation_audit.add_argument("--input", required=True)
    annotation_audit.add_argument("--output", default="outputs/analysis/annotation_protocol_audit.json")
    adjudication = subparsers.add_parser("adjudicate-stories")
    adjudication.add_argument("--input", required=True)
    adjudication.add_argument("--output", default="outputs/analysis/user_story_consistency.csv")
    adjudication.add_argument("--model", default=None)
    subparsers.add_parser("runtime")
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "validate":
        report = validate_project(config, formal=args.formal)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(2)
    elif args.command == "api-check":
        report = check_api_endpoints(config)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(2)
    elif args.command == "freeze-data":
        print(freeze_data(config).manifest)
    elif args.command == "build-kb":
        history, _, logs = load_frozen_data(config)
        knowledge = build_static_knowledge(config, history, logs)
        print(knowledge.save(knowledge_directory(config), config=config))
    elif args.command == "run":
        print(run_experiment(config, args.model, args.method, args.run, force=args.force))
    elif args.command == "run-matrix":
        for path in run_matrix(config, force=args.force):
            print(path)
    elif args.command == "human-loop-off":
        for path in run_human_loop_off_matrix(config, force=args.force):
            print(path)
    elif args.command == "gate-sensitivity":
        directories = run_gate_sensitivity(config, force=args.force)
        for path in directories:
            print(path)
        print(summarize_gate_sensitivity(config, directories))
    elif args.command == "supervised":
        if args.baseline in {"svm", "all"}:
            for path in run_svm_baselines(config, force=args.force):
                print(path)
        if args.baseline in {"bert", "all"}:
            for path in run_bert_baselines(config, force=args.force):
                print(path)
    elif args.command in {"interval-analysis", "human-assessment-prepare", "correction-resources"}:
        paths = _paths(args.predictions) if args.predictions else _default_predictions(config)
        if not paths:
            raise FileNotFoundError("No metadata-bound observed prediction files supplied")
        handler = {"interval-analysis": run_interval_analysis,
                   "human-assessment-prepare": prepare_human_assessment,
                   "correction-resources": run_correction_resource_analysis}[args.command]
        print(*handler(config, paths), sep="\n")
    elif args.command == "human-assessment-summary":
        print(*summarize_human_assessment(args.ratings, args.key, args.output), sep="\n")
    elif args.command == "similarity":
        print(compute_similarity_audit(config))
    elif args.command in {"low-similarity", "bootstrap", "cost", "retrieval-summary", "retrieval-stages", "duplicate-sensitivity"}:
        paths = _paths(args.predictions) if args.predictions else _default_predictions(config)
        if not paths:
            raise FileNotFoundError("No prediction files found; run experiments first.")
        assert_observed_artifacts(paths)
        if args.command == "low-similarity":
            print(*evaluate_low_similarity_subsets(config, paths), sep="\n")
        elif args.command == "bootstrap":
            print(run_confirmatory_bootstrap(config, paths))
        elif args.command == "cost":
            print(*summarize_cost_efficiency(config, paths), sep="\n")
        elif args.command == "retrieval-summary":
            frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
            output = ensure_dir(config.path("project", "output_root") / "analysis") / "retrieval_similarity_summary.csv"
            summarize_retrieval(frame).to_csv(output, index=False)
            print(output)
        elif args.command == "retrieval-stages":
            frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
            directory = ensure_dir(config.path("project", "output_root") / "analysis")
            output = directory / "retrieval_stage_statistics.csv"
            summarize_retrieval_stages(frame).to_csv(output, index=False)
            print(output)
            table11, table12 = manuscript_retrieval_tables(frame)
            table11_path = directory / "direct_retrieval_stages.csv"
            table12_path = directory / "final_context_composition.csv"
            table11.to_csv(table11_path, index=False)
            table12.to_csv(table12_path, index=False)
            write_json(
                directory / "retrieval_stage_context.metadata.json",
                {
                    "evidence_status": normalize_evidence_status(
                        config.get("project", {}).get("evidence_status")
                    ),
                    "artifact_sha256": {
                        table11_path.name: file_sha256(table11_path),
                        table12_path.name: file_sha256(table12_path),
                    },
                    "source_artifacts": [
                        {"file_name": path.name, "sha256": file_sha256(path)} for path in paths
                    ],
                    "table11_scope": "Direct retrieval stages only; similarity means exclude empty queries and item means include them.",
                    "table12_scope": "Mutually exclusive final selected context categories; category counts sum to final context items.",
                    "table12_categories": {
                        "selected_historical_items_mean": ["direct_historical"],
                        "selected_dynamic_items_mean": ["direct_dynamic"],
                        "additional_anchor_hierarchy_relation_items_mean": [
                            "anchor",
                            "lca",
                            "intermediate",
                            "parent_fallback",
                            "relation",
                            "hierarchy",
                        ],
                    },
                },
            )
            print(table11_path)
            print(table12_path)
        else:
            frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
            output = ensure_dir(config.path("project", "output_root") / "analysis") / "exact_duplicate_sensitivity.csv"
            exact_duplicate_sensitivity(frame).to_csv(output, index=False)
            print(output)
    elif args.command == "plots":
        metrics = _paths(args.predictions) if args.predictions else _default_metrics(config)
        for path in create_publication_figures(config, metrics):
            print(path)
    elif args.command == "summarize-results":
        metrics = _paths(args.metrics) if args.metrics else _default_metrics(config)
        predictions = _paths(args.predictions) if args.predictions else _default_predictions(config)
        if predictions:
            assert_paired_review_ids(predictions)
        print(*summarize_result_tables(config, metrics), sep="\n")
    elif args.command == "agreement":
        print(agreement_report(args.input, args.output))
    elif args.command == "audit-annotations":
        print(formal_annotation_audit(args.input, args.output))
    elif args.command == "adjudicate-stories":
        print(adjudicate_user_story_consistency(config, args.input, args.output, args.model))
    elif args.command == "runtime":
        print(*estimate_runtime(config), sep="\n")
    elif args.command == "smoke":
        freeze_data(config)
        history, _, logs = load_frozen_data(config)
        knowledge = build_static_knowledge(config, history, logs)
        knowledge.save(knowledge_directory(config), config=config)
        for path in run_matrix(config, force=args.force):
            print(path)
        print(compute_similarity_audit(config))
        print(*estimate_runtime(config), sep="\n")


if __name__ == "__main__":
    main()
