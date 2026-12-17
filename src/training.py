"""
LanguageLM — Day 05
Version-tolerant Seq2Seq training helpers for BanglaT5.

Provides:
- TrainingArguments with epoch-level validation and checkpoint saving.
- Best-checkpoint restoration using eval_loss.
- Early stopping.
- A Seq2SeqTrainer with compatibility handling for tokenizer /
  processing_class across Transformers versions.

IMPORTANT:
Pass a VALIDATION dataset as eval_dataset. Never use the final test set
for early stopping, hyperparameter selection, or best-checkpoint selection.
Keep the test set untouched until final evaluation.
"""

from __future__ import annotations

import inspect
from typing import Any

from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def build_training_arguments(
    output_dir: str = "outputs/languagelm",
    learning_rate: float = 2e-4,
    train_batch_size: int = 4,
    eval_batch_size: int = 4,
    epochs: int = 10,
    weight_decay: float = 0.01,
    logging_steps: int = 5,
    save_total_limit: int = 2,
    seed: int = 42,
    fp16: bool = False,
    early_stopping_patience: int = 2,
    early_stopping_threshold: float = 0.0,
) -> tuple[Seq2SeqTrainingArguments, EarlyStoppingCallback]:
    """
    Build compatible training arguments and an early-stopping callback.

    The installed Transformers version is inspected to choose
    eval_strategy vs evaluation_strategy.
    """
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if train_batch_size < 1 or eval_batch_size < 1:
        raise ValueError("Batch sizes must be at least 1.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be at least 1.")

    parameters = inspect.signature(
        Seq2SeqTrainingArguments.__init__
    ).parameters
    strategy_key = (
        "eval_strategy"
        if "eval_strategy" in parameters
        else "evaluation_strategy"
    )

    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "num_train_epochs": epochs,
        "weight_decay": weight_decay,
        "save_strategy": "epoch",
        "save_total_limit": save_total_limit,
        "predict_with_generate": True,
        "logging_steps": logging_steps,
        "fp16": fp16,
        "report_to": "none",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "seed": seed,
    }
    kwargs[strategy_key] = "epoch"

    training_args = Seq2SeqTrainingArguments(**kwargs)
    callback = EarlyStoppingCallback(
        early_stopping_patience=early_stopping_patience,
        early_stopping_threshold=early_stopping_threshold,
    )
    return training_args, callback


def build_seq2seq_trainer(
    model: Any,
    training_args: Seq2SeqTrainingArguments,
    train_dataset: Any,
    validation_dataset: Any,
    tokenizer: Any,
    data_collator: Any,
    early_stopping_callback: EarlyStoppingCallback | None = None,
    compute_metrics: Any | None = None,
) -> Seq2SeqTrainer:
    """
    Construct a Seq2SeqTrainer.

    `validation_dataset` must be a validation split, not the final test split.
    """
    if train_dataset is None or len(train_dataset) == 0:
        raise ValueError("train_dataset is empty.")
    if validation_dataset is None or len(validation_dataset) == 0:
        raise ValueError("validation_dataset is empty.")

    trainer_parameters = inspect.signature(
        Seq2SeqTrainer.__init__
    ).parameters

    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": data_collator,
    }

    if compute_metrics is not None:
        kwargs["compute_metrics"] = compute_metrics

    if "processing_class" in trainer_parameters:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer

    callbacks = []
    if early_stopping_callback is not None:
        callbacks.append(early_stopping_callback)
    if callbacks:
        kwargs["callbacks"] = callbacks

    return Seq2SeqTrainer(**kwargs)


def save_trained_model(trainer: Seq2SeqTrainer, tokenizer: Any) -> str:
    """Save the best-loaded model and tokenizer to the configured output dir."""
    output_dir = trainer.args.output_dir
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
