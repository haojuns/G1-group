from __future__ import annotations

from typing import Any

from peft import PeftModel
from transformers import Trainer

from g1_lora.data import load_glue_data, validation_split_name
from g1_lora.metrics import build_compute_metrics
from g1_lora.model import load_base_model


def evaluate_saved_adapter(cfg: dict[str, Any]) -> dict[str, float]:
    adapter_path = cfg["adapter_path"]
    tokenized, _tokenizer, data_collator, num_labels = load_glue_data(cfg)
    base_model = load_base_model(cfg, num_labels)
    model = PeftModel.from_pretrained(base_model, adapter_path)

    task_name = cfg["task_name"].lower()
    trainer = Trainer(
        model=model,
        eval_dataset=tokenized[validation_split_name(task_name)],
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(task_name),
    )
    return trainer.evaluate()
