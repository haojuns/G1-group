#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from g1_lora.adapters import evaluate_saved_adapter
from g1_lora.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved LoRA adapter.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--adapter-path", help="Override adapter_path in the config.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.adapter_path:
        cfg["adapter_path"] = args.adapter_path
    metrics = evaluate_saved_adapter(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
