from __future__ import annotations

from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification


BERT_LOCATION_GROUPS = {
    "qv": ("attention.self.query", "attention.self.value"),
    "qkv": ("attention.self.query", "attention.self.key", "attention.self.value"),
    "all": (
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ),
}


def load_base_model(cfg: dict[str, Any], num_labels: int):
    return AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name_or_path"],
        num_labels=num_labels,
        local_files_only=cfg.get("local_files_only", False),
    )


def discover_lora_locations(model: torch.nn.Module, location_group: str = "qv") -> list[str]:
    suffixes = BERT_LOCATION_GROUPS.get(location_group)
    if suffixes is None:
        raise ValueError(f"Unknown location_group={location_group}. Use one of {sorted(BERT_LOCATION_GROUPS)}")

    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith("bert.encoder.layer") and name.endswith(suffixes):
            names.append(name)
    if not names:
        raise RuntimeError(f"No LoRA candidate modules found for location_group={location_group}")
    return names


def attach_lora(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    target_modules: list[str] | None = None,
    rank: int | None = None,
):
    lora_cfg = cfg.get("lora", {})
    target_modules = target_modules or lora_cfg.get("target_modules", ["query", "value"])
    rank = int(rank or lora_cfg.get("r", 8))

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=int(lora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.1)),
        bias=lora_cfg.get("bias", "none"),
        target_modules=target_modules,
        modules_to_save=lora_cfg.get("modules_to_save", ["classifier"]),
    )
    return get_peft_model(model, peft_config)


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int, float]:
    trainable = 0
    total = 0
    for param in model.parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
    ratio = 100.0 * trainable / total if total else 0.0
    return trainable, total, ratio
