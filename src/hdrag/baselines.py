from __future__ import annotations

import json
import gc
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import Config
from .data import load_frozen_data
from .metrics import summarize_predictions
from .provenance import normalize_evidence_status
from .utils import ensure_dir, environment_metadata, file_sha256, read_json, stable_hash, write_json


class EncodedReviewDataset:
    """Pickle-safe pre-tokenized dataset for macOS DataLoader workers."""

    def __init__(self, encodings: dict[str, list[list[int]]], targets: list[int] | None = None) -> None:
        self.encodings = encodings
        self.targets = targets

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        if self.targets is not None:
            item["labels"] = self.targets[index]
        return item


def _baseline_signature(config: Config, baseline: str, seed: int) -> str:
    frozen = config.path("project", "frozen_data_dir")
    return stable_hash(
        baseline,
        seed,
        json.dumps(config["supervised"], sort_keys=True, default=str),
        file_sha256(frozen / "historical_reviews.csv"),
        file_sha256(frozen / "test_reviews.csv"),
        file_sha256(Path(__file__)),
        length=40,
    )


def _temporal_train_validation(frame: pd.DataFrame, validation_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(["date", "review_id"], kind="stable").reset_index(drop=True)
    split = int(math.floor(len(ordered) * (1.0 - validation_fraction)))
    if split <= 0 or split >= len(ordered):
        raise ValueError("Temporal train/validation split would be empty")
    train = ordered.iloc[:split].copy()
    validation = ordered.iloc[split:].copy()
    if train["date"].max() > validation["date"].min():
        raise AssertionError("Temporal validation split is not chronological")
    return train, validation


def _svm_pipeline(config: Config, c_value: float, class_weight: str | None, seed: int) -> Pipeline:
    section = config["supervised"]
    word_range = tuple(int(value) for value in section["word_ngram_range"])
    char_range = tuple(int(value) for value in section["char_ngram_range"])
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=word_range,
                    sublinear_tf=True,
                    min_df=2,
                    max_features=int(section["word_max_features"]),
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    analyzer="char_wb",
                    ngram_range=char_range,
                    sublinear_tf=True,
                    min_df=2,
                    max_features=int(section["char_max_features"]),
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("tfidf", features),
            (
                "classifier",
                LinearSVC(C=float(c_value), class_weight=class_weight, random_state=seed, dual="auto", max_iter=10000),
            ),
        ]
    )


def _select_svm(
    config: Config,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    label_column: str,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for c_value in config["supervised"]["svm_c_values"]:
        for configured_weight in config["supervised"]["svm_class_weights"]:
            class_weight = None if str(configured_weight).casefold() == "none" else configured_weight
            pipeline = _svm_pipeline(config, float(c_value), class_weight, seed)
            pipeline.fit(train["comment"], train[label_column])
            prediction = pipeline.predict(validation["comment"])
            score = f1_score(validation[label_column], prediction, average="macro", zero_division=0)
            rows.append({"C": float(c_value), "class_weight": class_weight, "validation_macro_f1": float(score)})
    best = max(rows, key=lambda row: (row["validation_macro_f1"], -row["C"], str(row["class_weight"])))
    return best, rows


def _empty_prediction_frame(test: pd.DataFrame, model: str, method: str, run: int) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "review_id": test["review_id"],
            "date": test["date"],
            "iteration": test["iteration"],
            "comment": test["comment"],
            "model": model,
            "method": method,
            "run": run,
            "gt_has_requirement": test["has_requirement"],
            "gt_label": test["final_label"],
            "gt_who": test["who"],
            "gt_what": test["what"],
            "gt_why": test["why"],
            "gt_user_story": test["user_story"],
        }
    )
    result["pred_who"] = ""
    result["pred_what"] = ""
    result["pred_why"] = ""
    result["pred_user_story"] = ""
    result["pred_confidence"] = np.nan
    result["pred_schema_valid"] = True
    result["forced_schema_valid"] = False
    result["forced_what"] = ""
    result["what_similarity_e2e"] = 0.0
    result["what_similarity_forced"] = np.nan
    result["retrieval_max_similarity"] = np.nan
    result["total_elapsed_seconds"] = 0.0
    result["prompt_tokens"] = 0
    result["completion_tokens"] = 0
    return result


def run_svm_baselines(config: Config, force: bool = False) -> list[Path]:
    history, test, _ = load_frozen_data(config)
    train, validation = _temporal_train_validation(history, float(config["supervised"]["validation_fraction"]))
    train = train.assign(binary_label=train["has_requirement"])
    validation = validation.assign(binary_label=validation["has_requirement"])
    history = history.assign(binary_label=history["has_requirement"])
    outputs: list[Path] = []
    for seed in config["supervised"]["seeds"]:
        output = ensure_dir(config.path("project", "output_root") / "baselines" / "svm" / f"seed_{seed}")
        predictions_path = output / "predictions.csv"
        signature = _baseline_signature(config, "svm", int(seed))
        selection_path = output / "selection.json"
        if predictions_path.exists() and selection_path.exists() and not force:
            if read_json(selection_path).get("baseline_signature") == signature:
                outputs.append(output)
                continue
        started = time.perf_counter()
        binary_best, binary_grid = _select_svm(config, train, validation, "binary_label", int(seed))
        three_best, three_grid = _select_svm(config, train, validation, "final_label", int(seed))
        binary_model = _svm_pipeline(config, binary_best["C"], binary_best["class_weight"], int(seed))
        three_model = _svm_pipeline(config, three_best["C"], three_best["class_weight"], int(seed))
        binary_model.fit(history["comment"], history["binary_label"])
        three_model.fit(history["comment"], history["final_label"])
        frame = _empty_prediction_frame(test, "tfidf_linear_svm", "supervised_svm", int(seed))
        frame["pred_has_requirement"] = binary_model.predict(test["comment"])
        raw_three_class = three_model.predict(test["comment"])
        frame["pred_label"] = np.where(frame["pred_has_requirement"].eq("yes"), raw_three_class, "none")
        elapsed = time.perf_counter() - started
        frame["total_elapsed_seconds"] = elapsed / len(frame)
        frame.to_csv(predictions_path, index=False)
        summarize_predictions(frame).to_csv(output / "metrics.csv", index=False)
        joblib.dump(binary_model, output / "binary_model.joblib", compress=3)
        joblib.dump(three_model, output / "three_class_model.joblib", compress=3)
        write_json(
            output / "selection.json",
            {
                "seed": seed,
                "split": {
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "train_end": train["date"].max(),
                    "validation_start": validation["date"].min(),
                },
                "binary": {"selected": binary_best, "grid": binary_grid},
                "three_class": {"selected": three_best, "grid": three_grid},
                "retrained_on_full_history": True,
                "wall_seconds": elapsed,
                "environment": environment_metadata(config.root),
                "baseline_signature": signature,
                "artifact_sha256": {
                    "predictions.csv": file_sha256(predictions_path),
                    "metrics.csv": file_sha256(output / "metrics.csv"),
                },
                "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            },
        )
        outputs.append(output)
    return outputs


def _run_bert_task(
    config: Config,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    full_history: pd.DataFrame,
    test: pd.DataFrame,
    label_column: str,
    labels: list[str],
    seed: int,
    output: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            EarlyStoppingCallback,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            default_data_collator,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError("BERT baselines require `pip install -e '.[bert]'`.") from exc

    section = config["supervised"]
    torch.set_num_threads(int(section.get("bert_torch_num_threads", max(1, (os.cpu_count() or 2) - 2))))
    checkpoint = section["bert_checkpoint"]
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    if torch.backends.mps.is_available():
        gc.collect()
        torch.mps.empty_cache()

    class MPSCacheCallback(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            interval = int(section.get("bert_mps_empty_cache_steps", 0))
            if interval > 0 and torch.backends.mps.is_available() and state.global_step % interval == 0:
                gc.collect()
                torch.mps.empty_cache()
            return control

    def make_dataset(frame: pd.DataFrame, labeled: bool = True) -> EncodedReviewDataset:
        encodings = tokenizer(
            frame["comment"].fillna("").astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=int(section["bert_max_length"]),
        )
        targets = [label_to_id[value] for value in frame[label_column]] if labeled else None
        return EncodedReviewDataset(dict(encodings), targets)

    def compute_metrics(evaluation: Any) -> dict[str, float]:
        predictions = np.argmax(evaluation.predictions, axis=1)
        return {"macro_f1": float(f1_score(evaluation.label_ids, predictions, average="macro", zero_division=0))}

    set_seed(seed)
    selection_dir = ensure_dir(output / f"{label_column}_selection")
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    arguments = TrainingArguments(
        output_dir=str(selection_dir),
        num_train_epochs=float(section["bert_epochs"]),
        learning_rate=float(section["bert_learning_rate"]),
        per_device_train_batch_size=int(section["bert_batch_size"]),
        per_device_eval_batch_size=int(section["bert_batch_size"]),
        gradient_accumulation_steps=int(section.get("bert_gradient_accumulation_steps", 1)),
        weight_decay=float(section["bert_weight_decay"]),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        data_seed=seed,
        dataloader_pin_memory=False,
        dataloader_num_workers=int(section.get("bert_dataloader_num_workers", 0)),
        dataloader_persistent_workers=int(section.get("bert_dataloader_num_workers", 0)) > 0,
        dataloader_prefetch_factor=(
            int(section.get("bert_dataloader_prefetch_factor", 2))
            if int(section.get("bert_dataloader_num_workers", 0)) > 0
            else None
        ),
        report_to=[],
    )
    callbacks: list[Any] = [
        EarlyStoppingCallback(early_stopping_patience=int(section["bert_early_stopping_patience"]))
    ]
    if int(section.get("bert_mps_empty_cache_steps", 0)) > 0:
        callbacks.append(MPSCacheCallback())
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=make_dataset(train),
        eval_dataset=make_dataset(validation),
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    resume_checkpoint: Path | None = None
    if bool(section.get("bert_resume_from_checkpoint", False)):
        checkpoints = sorted(
            selection_dir.glob("checkpoint-*"),
            key=lambda path: int(path.name.rsplit("-", 1)[-1]),
        )
        if checkpoints:
            resume_checkpoint = checkpoints[-1]
    train_result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None
    )
    best_checkpoint = trainer.state.best_model_checkpoint
    best_epoch_value: float | None = None
    if best_checkpoint:
        try:
            best_step = int(Path(best_checkpoint).name.rsplit("-", 1)[-1])
            matching = [entry for entry in trainer.state.log_history if entry.get("step") == best_step and "eval_macro_f1" in entry]
            if matching:
                best_epoch_value = float(matching[-1]["epoch"])
        except (TypeError, ValueError):
            best_epoch_value = None
    best_epoch = int(max(1, round(best_epoch_value or float(trainer.state.epoch or 1))))
    best_validation_metric = trainer.state.best_metric
    selection_train_metrics = train_result.metrics
    final_trainer = trainer
    retrained = bool(section.get("bert_retrain_full_history", True))
    if retrained:
        del trainer
        del model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        set_seed(seed)
        final_model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            num_labels=len(labels),
            id2label=id_to_label,
            label2id=label_to_id,
        )
        final_arguments = TrainingArguments(
            output_dir=str(ensure_dir(output / f"{label_column}_final")),
            num_train_epochs=best_epoch,
            learning_rate=float(section["bert_learning_rate"]),
            per_device_train_batch_size=int(section["bert_batch_size"]),
            per_device_eval_batch_size=int(section["bert_batch_size"]),
            gradient_accumulation_steps=int(section.get("bert_gradient_accumulation_steps", 1)),
            weight_decay=float(section["bert_weight_decay"]),
            eval_strategy="no",
            save_strategy="no",
            logging_strategy="epoch",
            seed=seed,
            data_seed=seed,
            dataloader_pin_memory=False,
            dataloader_num_workers=int(section.get("bert_dataloader_num_workers", 0)),
            dataloader_persistent_workers=int(section.get("bert_dataloader_num_workers", 0)) > 0,
            dataloader_prefetch_factor=(
                int(section.get("bert_dataloader_prefetch_factor", 2))
                if int(section.get("bert_dataloader_num_workers", 0)) > 0
                else None
            ),
            report_to=[],
        )
        final_trainer = Trainer(
            model=final_model,
            args=final_arguments,
            train_dataset=make_dataset(full_history),
            data_collator=default_data_collator,
            callbacks=[MPSCacheCallback()] if int(section.get("bert_mps_empty_cache_steps", 0)) > 0 else None,
        )
        final_trainer.train()
    prediction = final_trainer.predict(make_dataset(test, labeled=False))
    predicted_ids = np.argmax(prediction.predictions, axis=1)
    metadata = {
        "checkpoint": checkpoint,
        "labels": labels,
        "seed": seed,
        "best_checkpoint": best_checkpoint,
        "best_validation_metric": best_validation_metric,
        "selected_epoch": best_epoch,
        "retrained_on_full_history": retrained,
        "selection_train_metrics": selection_train_metrics,
        "resumed_from_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
    }
    return np.asarray([id_to_label[int(index)] for index in predicted_ids]), metadata


def run_bert_baselines(config: Config, force: bool = False) -> list[Path]:
    history, test, _ = load_frozen_data(config)
    train, validation = _temporal_train_validation(history, float(config["supervised"]["validation_fraction"]))
    outputs: list[Path] = []
    for seed in config["supervised"]["seeds"]:
        output = ensure_dir(config.path("project", "output_root") / "baselines" / "bert" / f"seed_{seed}")
        predictions_path = output / "predictions.csv"
        signature = _baseline_signature(config, "bert", int(seed))
        training_metadata_path = output / "training_metadata.json"
        if predictions_path.exists() and training_metadata_path.exists() and not force:
            if read_json(training_metadata_path).get("baseline_signature") == signature:
                outputs.append(output)
                continue
        started = time.perf_counter()
        binary, binary_meta = _run_bert_task(
            config, train, validation, history, test, "has_requirement", ["no", "yes"], int(seed), output
        )
        three_class, three_meta = _run_bert_task(
            config,
            train,
            validation,
            history,
            test,
            "final_label",
            ["none", "functional", "non-functional"],
            int(seed),
            output,
        )
        elapsed = time.perf_counter() - started
        frame = _empty_prediction_frame(test, "bert_base_uncased", "supervised_bert", int(seed))
        frame["pred_has_requirement"] = binary
        frame["pred_label"] = np.where(frame["pred_has_requirement"].eq("yes"), three_class, "none")
        frame["total_elapsed_seconds"] = elapsed / len(frame)
        frame.to_csv(predictions_path, index=False)
        summarize_predictions(frame).to_csv(output / "metrics.csv", index=False)
        write_json(
            output / "training_metadata.json",
            {
                "binary": binary_meta,
                "three_class": three_meta,
                "wall_seconds": elapsed,
                "environment": environment_metadata(config.root),
                "baseline_signature": signature,
                "artifact_sha256": {
                    "predictions.csv": file_sha256(predictions_path),
                    "metrics.csv": file_sha256(output / "metrics.csv"),
                },
                "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            },
        )
        outputs.append(output)
    return outputs
