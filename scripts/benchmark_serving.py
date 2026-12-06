#!/usr/bin/env python
"""Benchmark the serving API."""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark-serving", *sys.argv[1:]]))
