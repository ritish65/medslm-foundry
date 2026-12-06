#!/usr/bin/env python
"""Run supervised fine-tuning/adapter comparison training."""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train-sft", *sys.argv[1:]]))
