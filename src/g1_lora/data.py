from __future__ import annotations

from typing import Any

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


TASK_TO_KEYS = {
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
    "mnli": ("premise", "hypothesis"),
}


def load_glue_data(cfg: dict[str, Any]) -> tuple[DatasetDict, Any, Any, int]:
    task_name = cfg["task_name"].lower()
    if task_name not in TASK_TO_KEYS:
        raise ValueError(f"Unsupported GLUE task: {task_name}. Supported: {sorted(TASK_TO_KEYS)}")

    model_name = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        local_files_only=cfg.get("local_files_only", False),
    )

    raw = load_dataset("glue", task_name, cache_dir=cfg.get("data_cache_dir"))
    sentence1_key, sentence2_key = TASK_TO_KEYS[task_name]
    max_length = int(cfg.get("max_length", 128))

    def preprocess(examples: dict[str, Any]) -> dict[str, Any]:
        if sentence2_key is None:
            return tokenizer(examples[sentence1_key], truncation=True, max_length=max_length)
        return tokenizer(
            examples[sentence1_key],
            examples[sentence2_key],
            truncation=True,
            max_length=max_length,
        )

    tokenized = raw.map(preprocess, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    keep_cols = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    for split in tokenized:
        remove_cols = [col for col in tokenized[split].column_names if col not in keep_cols]
        tokenized[split] = tokenized[split].remove_columns(remove_cols)

    num_labels = raw["train"].features["label"].num_classes
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return tokenized, tokenizer, data_collator, num_labels


def validation_split_name(task_name: str) -> str:
    task_name = task_name.lower()
    if task_name == "mnli":
        return "validation_matched"
    return "validation"
