from __future__ import annotations

import argparse
import sys
from typing import Sequence

from hdrag.cli import main


def dispatch(command: str, defaults: Sequence[str] = ()) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="configs/default.yaml")
    known, remaining = parser.parse_known_args()
    main(["--config", known.config, command, *defaults, *remaining])
