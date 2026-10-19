"""Integration boundaries for private configuration, requests, and public exports."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from hdrag.config import Config, load_config
from hdrag.llm import OpenAIBackend, validate_sampling_compatibility
from hdrag.prompts import classification_prompt
from hdrag.revision_analysis import correction_resource_tables
from hdrag.validation import validate_project
from hdrag.knowledge import _gmm_labels
from hdrag.utils import recorded_usage_total


ROOT = Path(__file__).resolve().parents[1]


def test_private_environment_overlay_and_explicit_config_are_distinct(tmp_path, monkeypatch):
    private = tmp_path / "private.yaml"
    private.write_text("data:\n  historical_cutoff: private-boundary\n")
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("project:\n  seed: 17\n")
    monkeypatch.setenv("HDRAG_PRIVATE_CONFIG", str(private))
    configured = load_config(ROOT / "configs/default.yaml", root=ROOT)
    assert configured["data"]["historical_cutoff"] == "private-boundary"
    configured = load_config(explicit, root=ROOT)
    assert configured["project"]["seed"] == 17
    assert "data" not in configured.raw


def test_config_creator_does_not_copy_environment_selected_private_values(tmp_path):
    private = tmp_path / "private.yaml"
    private.write_text("data:\n  private_marker: local-only-binding\n")
    target = tmp_path / "generated.local.yaml"
    env = dict(os.environ, HDRAG_PRIVATE_CONFIG=str(private))
    subprocess.run([sys.executable, str(ROOT / "scripts/create_local_config.py"), "--output", str(target)],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    value = target.read_text()
    assert "local-only-binding" not in value
    assert yaml.safe_load(value)["data"]["historical_cutoff"] == "REQUIRED"


def test_public_profile_validation_requires_private_bindings(tmp_path, monkeypatch):
    monkeypatch.delenv("HDRAG_PRIVATE_CONFIG", raising=False)
    config = load_config(ROOT / "configs/default.yaml", root=ROOT)
    config.raw["project"]["output_root"] = str(tmp_path / "outputs")
    report = validate_project(config, formal=True)
    assert not report["ok"]
    assert "Private data configuration" in report["errors"][0]


@pytest.mark.parametrize("style", ["responses", "chat"])
def test_sampling_controls_reach_the_request_payload(style):
    received = {}
    def create(**kwargs):
        received.update(kwargs)
        usage = SimpleNamespace(input_tokens=17, output_tokens=4, prompt_tokens=17, completion_tokens=4)
        return SimpleNamespace(output_text='{}', id="request", usage=usage,
                               choices=[SimpleNamespace(message=SimpleNamespace(content='{}'), finish_reason="stop")])
    backend = OpenAIBackend.__new__(OpenAIBackend)
    backend.api_style = style
    backend.model_id = "test-model"
    backend.model_config = {}
    backend.temperature = .2
    backend.top_p = 1.
    backend.max_output_tokens = 4096
    backend.aggregation_temperature = .1
    backend.aggregation_max_output_tokens = 4096
    backend.send_sampling_parameters = True
    backend.client = SimpleNamespace(responses=SimpleNamespace(create=create),
                                    chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    backend.generate("system", "user", "classification")
    assert received["temperature"] == .2 and received["top_p"] == 1.
    backend.generate("system", "user", "summary")
    assert received["temperature"] == .1


def resource_predictions():
    return pd.DataFrame([dict(model="test", method="hdrag", run=run, review_id=f"r{i}", iteration=1,
        gt_label="functional" if i else "none", pred_label="functional" if i else "none",
        gt_has_requirement="yes" if i else "no", pred_has_requirement="yes" if i else "no",
        prompt_tokens=10, completion_tokens=3, total_elapsed_seconds=.2)
        for run in [1,2,3] for i in range(2)])


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, .5, "missing"])
def test_resource_export_rejects_incomplete_or_invalid_usage(value):
    frame = resource_predictions()
    frame["prompt_tokens"] = frame["prompt_tokens"].astype(object)
    frame.loc[0, "prompt_tokens"] = value
    with pytest.raises(ValueError):
        correction_resource_tables(frame)


def test_numeric_token_strings_are_aggregated_numerically():
    frame = resource_predictions()
    frame["prompt_tokens"] = frame["prompt_tokens"].astype(str)
    _, resources = correction_resource_tables(frame)
    assert resources.input_tokens_per_1000.iloc[0] == 10000


def test_application_context_is_injected_only_when_supplied_privately():
    generic, user = classification_prompt("target", [])
    named, _ = classification_prompt("target", [], application_name="sample product")
    assert "sample product" not in generic and "sample product" in named
    assert "Required JSON schema:" in user


def audit_module():
    spec = importlib.util.spec_from_file_location("public_audit", ROOT / "scripts/audit_public_tree.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["data/reviews.csv", "configs/experiment.local.yaml", "outputs/report.json",
                                 "figure.png", "cache/artifact.npy", "../outside.py"])
def test_public_inventory_rejects_data_and_private_artifact_paths(name):
    assert not audit_module().allowed_path(name)


def test_secret_signature_is_rejected_without_returning_the_value():
    module = audit_module()
    secret = "sk" + "-" + "A"*32
    failures = module.audit_content("src/hdrag/example.py", secret.encode())
    assert "credential-token" in failures
    assert all(secret not in label for label in failures)


def test_real_gmm_respects_separated_groups_and_minimum_membership():
    rng = np.random.default_rng(3)
    matrix = np.concatenate([rng.normal(-6, .1, size=(20,2)), rng.normal(6, .1, size=(20,2))])
    config = Config({"hierarchy": {"min_cluster_size": 10, "max_components": 4}}, ROOT, ROOT / "configs/default.yaml")
    labels, metadata = _gmm_labels(matrix, config, 42)
    assert metadata["components"] == 2
    assert np.bincount(labels).tolist() == [20,20]


def test_nonconverged_and_failed_gmm_candidates_cannot_win(monkeypatch):
    class Candidate:
        def __init__(self, n_components, **kwargs):
            self.n_components = n_components
            self.converged_ = n_components != 2
        def fit(self, matrix):
            if self.n_components == 3:
                raise ValueError("numerical failure")
            return self
        def bic(self, matrix):
            return -100*self.n_components
        def predict_proba(self, matrix):
            return np.ones((len(matrix), 1))
    monkeypatch.setattr("hdrag.knowledge.GaussianMixture", Candidate)
    config = Config({"hierarchy": {"min_cluster_size": 10, "max_components": 3}}, ROOT, ROOT / "configs/default.yaml")
    labels, metadata = _gmm_labels(np.ones((30,2)), config, 42)
    assert metadata["components"] == 1 and np.all(labels == 0)


@pytest.mark.parametrize("missing", [None, np.nan])
def test_unknown_request_usage_remains_unknown(missing):
    assert recorded_usage_total([7, missing], preserve_missing=True) is None
    with pytest.raises(ValueError):
        recorded_usage_total([7, missing])
    assert recorded_usage_total([]) == 0


@pytest.mark.parametrize("name", ["gpt-5", "gpt-5-mini", "gpt-5-2025-08-07"])
def test_native_incompatible_sampling_is_rejected_before_a_request(name):
    with pytest.raises(ValueError, match="no request was sent"):
        validate_sampling_compatibility({"backend": "openai", "model_id": name,
                                         "send_sampling_parameters": True})
