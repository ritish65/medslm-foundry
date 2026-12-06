#!/usr/bin/env python
"""Train the educational tiny transformer. Requires the optional training dependencies."""

import argparse
import json

from medslm_foundry.tiny_transformer.run import run_tiny_training


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML tiny-training config")
    args = parser.parse_args()
    metrics = run_tiny_training(args.config)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
