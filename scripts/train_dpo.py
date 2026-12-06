#!/usr/bin/env python
"""Run preference optimization training."""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train-dpo", *sys.argv[1:]]))
