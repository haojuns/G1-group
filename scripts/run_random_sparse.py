#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from g1_lora.config import ensure_dir, load_yaml
from g1_lora.data import load_glue_data
from g1_lora.model import discover_lora_locations, load_base_model
from g1_lora.sparse.random_selection import random_select_modules
from g1_lora.training import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run random module selection baseline.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    _tokenized, _tokenizer, _collator, num_labels = load_glue_data(cfg)
    base_model = load_base_model(cfg, num_labels)
    candidates = discover_lora_locations(base_model, cfg.get("location_group", "qv"))

    baseline_cfg = cfg.get("baseline", {})
    fractions = baseline_cfg.get("fractions", [0.25, 0.5, 0.75])
    rank = int(baseline_cfg.get("rank", cfg.get("lora", {}).get("r", 8)))
    seed = int(cfg.get("seed", 42))

    all_results = []
    for fraction in fractions:
        selected = random_select_modules(candidates, float(fraction), seed=seed)
        run_cfg = copy.deepcopy(cfg)
        suffix = f"random_f{int(float(fraction) * 100):03d}_r{rank}_seed{seed}"
        run_cfg["output_dir"] = str(Path(cfg["output_dir"]) / suffix)
        run_cfg["result_path"] = str(Path(cfg["result_dir"]) / f"{suffix}.json")
        result = train_and_evaluate(
            run_cfg,
            target_modules=selected,
            rank=rank,
            extra_result_fields={
                "baseline": "random_module_selection",
                "fraction": float(fraction),
                "num_candidates": len(candidates),
                "num_selected": len(selected),
            },
        )
        all_results.append(result)

    ensure_dir(cfg["result_dir"])
    summary_path = Path(cfg["result_dir"]) / "random_sparse_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
