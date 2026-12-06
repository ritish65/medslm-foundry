#!/usr/bin/env python
"""Package a model artifact with integrity hashes."""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["package-model", *sys.argv[1:]]))
