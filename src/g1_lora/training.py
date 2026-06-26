from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from transformers import Trainer, TrainingArguments

from g1_lora.config import ensure_dir
from g1_lora.data import load_glue_data, validation_split_name
from g1_lora.metrics import build_compute_metrics, primary_metric_name
from g1_lora.model import attach_lora, count_trainable_parameters, load_base_model


def build_training_args(cfg: dict[str, Any], metric_name: str) -> TrainingArguments:
    train_cfg = cfg.get("training", {})
    kwargs = {
        "output_dir": cfg["output_dir"],
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 16)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 32)),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "logging_steps": int(train_cfg.get("logging_steps", 50)),
        "save_strategy": train_cfg.get("save_strategy", "epoch"),
        "load_best_model_at_end": bool(train_cfg.get("load_best_model_at_end", True)),
        "metric_for_best_model": f"eval_{metric_name}",
        "greater_is_better": True,
        "report_to": train_cfg.get("report_to", "none"),
        "seed": int(cfg.get("seed", 42)),
    }
    if "max_steps" in train_cfg:
        kwargs["max_steps"] = int(train_cfg["max_steps"])
    if "disable_tqdm" in train_cfg:
        kwargs["disable_tqdm"] = bool(train_cfg["disable_tqdm"])
    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = train_cfg.get("eval_strategy", "epoch")
    else:
        kwargs["evaluation_strategy"] = train_cfg.get("eval_strategy", "epoch")
    return TrainingArguments(**kwargs)


def train_and_evaluate(
    cfg: dict[str, Any],
    target_modules: list[str] | None = None,
    rank: int | None = None,
    extra_result_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_dir(cfg["output_dir"])
    if cfg.get("result_path"):
        ensure_dir(Path(cfg["result_path"]).parent)

    tokenized, _tokenizer, data_collator, num_labels = load_glue_data(cfg)
    model = load_base_model(cfg, num_labels)
    model = attach_lora(model, cfg, target_modules=target_modules, rank=rank)

    trainable, total, ratio = count_trainable_parameters(model)
    print(f"Trainable parameters: {trainable:,} / {total:,} ({ratio:.4f}%)")

    task_name = cfg["task_name"].lower()
    metric_name = primary_metric_name(task_name)
    split_name = validation_split_name(task_name)
    train_dataset = tokenized["train"]
    eval_dataset = tokenized[split_name]
    if cfg.get("max_train_samples"):
        train_dataset = train_dataset.select(range(min(int(cfg["max_train_samples"]), len(train_dataset))))
    if cfg.get("max_eval_samples"):
        eval_dataset = eval_dataset.select(range(min(int(cfg["max_eval_samples"]), len(eval_dataset))))

    trainer = Trainer(
        model=model,
        args=build_training_args(cfg, metric_name),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(task_name),
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(cfg["output_dir"])

    result = {
        "task_name": task_name,
        "output_dir": cfg["output_dir"],
        "target_modules": target_modules or cfg.get("lora", {}).get("target_modules", ["query", "value"]),
        "rank": rank or cfg.get("lora", {}).get("r", 8),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_ratio_percent": ratio,
        "metrics": metrics,
    }
    if extra_result_fields:
        result.update(extra_result_fields)

    result_path = cfg.get("result_path")
    if result_path:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result
