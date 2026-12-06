#!/usr/bin/env python
"""Build a versioned dataset. Example: python scripts/build_dataset.py --config configs/data/demo.yaml"""

import sys

from medslm_foundry.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["build-dataset", *sys.argv[1:]]))
