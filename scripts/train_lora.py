#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from g1_lora.config import load_yaml
from g1_lora.training import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one task-specific BERT LoRA adapter.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
