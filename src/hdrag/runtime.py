from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config
from .data import load_frozen_data
from .utils import ensure_dir, write_json


def estimate_runtime(config: Config) -> tuple[Path, Path]:
    """Create a transparent, configuration-driven runtime estimate.

    No machine-, provider-, or author-run timings are embedded in the code.
    Supply latency scenarios and per-method non-API allowances in the optional
    ``runtime`` configuration section when an estimate is required.
    """
    runtime = config.get("runtime", {})
    scenarios = runtime.get("latency_scenarios_seconds")
    overhead_seconds = runtime.get("method_overhead_seconds")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("runtime.latency_scenarios_seconds must define one or more named latency scenarios")
    if not isinstance(overhead_seconds, dict):
        raise ValueError("runtime.method_overhead_seconds must map every evaluated method to an allowance")

    history, test, logs = load_frozen_data(config)
    positive = int(test["has_requirement"].eq("yes").sum())
    force_generation = bool(config["experiments"].get("force_generation_on_ground_truth_positive", False))
    calls_per_run = len(test) + positive if force_generation else len(test)
    concurrency = max(1, int(config["llm"].get("concurrency", 1)))
    methods = list(config["experiments"]["methods"])
    missing = [method for method in methods if method not in overhead_seconds]
    if missing:
        raise ValueError(f"runtime.method_overhead_seconds is missing methods: {missing}")

    rows: list[dict[str, Any]] = []
    for model in config["experiments"]["models"]:
        for method in methods:
            overhead = float(overhead_seconds[method])
            for scenario, latency in scenarios.items():
                latency_seconds = float(latency)
                api_wall = calls_per_run * latency_seconds / concurrency
                rows.append(
                    {
                        "experiment": "llm_run",
                        "model": model,
                        "method": method,
                        "scenario": str(scenario),
                        "calls": calls_per_run,
                        "concurrency": concurrency,
                        "latency_seconds_per_call": latency_seconds,
                        "non_api_overhead_seconds": overhead,
                        "estimated_minutes_per_run": (api_wall + overhead) / 60,
                        "estimated_minutes_for_configured_runs": (
                            (api_wall + overhead) / 60 * len(config["experiments"]["runs"])
                        ),
                    }
                )
    estimate = pd.DataFrame(rows)
    output_dir = ensure_dir(config.path("project", "output_root") / "runtime")
    csv_path = output_dir / "runtime_estimates.csv"
    json_path = output_dir / "runtime_summary.json"
    estimate.to_csv(csv_path, index=False)
    write_json(
        json_path,
        {
            "data": {
                "historical_reviews": len(history),
                "test_reviews": len(test),
                "positive_generation_cases": positive,
                "historical_logs": len(logs),
            },
            "llm_calls_per_run": calls_per_run,
            "generation_policy": "forced-positive" if force_generation else "end-to-end",
            "latency_scenarios_seconds": scenarios,
            "method_overhead_seconds": overhead_seconds,
            "assumptions": [
                "The estimate is derived only from the active configuration and frozen data manifest.",
                "Provider rate limits, retries, cache hits, and hierarchy-summary fan-out can materially change wall time.",
            ],
        },
    )
    return csv_path, json_path
