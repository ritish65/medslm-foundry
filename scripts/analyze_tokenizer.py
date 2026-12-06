#!/usr/bin/env python
"""Analyze tokenizer behavior on biomedical text."""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["analyze-tokenizer", *sys.argv[1:]]))
