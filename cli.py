#!/usr/bin/env python3
"""Command line for AI agents and scripts. Every command prints one JSON document.

    python cli.py --help
    python cli.py inspect my_data/table.xlsx
    python cli.py benchmark my_data/table.xlsx --inputs A,B,C --outputs Y --folds 5 --repeats 3
    python cli.py edge run <model> --device esp32

See .claude/skills/regression-models/SKILL.md for the full guide.
"""

import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from agent.cli import main

    sys.exit(main())
