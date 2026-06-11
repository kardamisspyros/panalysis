"""app_paths.py — central path bootstrap for the folder-organized layout.

This project keeps a *flat* import graph (``from engine import ...``,
``from indicators import ...``) even though the source modules now live in
topic folders (core/, execution/, ui/, ...). Importing this module once at
process start prepends every source package directory to ``sys.path`` so those
absolute imports keep resolving regardless of which folder a module lives in.

It also exposes the canonical locations for runtime data:

  * ``PROJECT_ROOT``   — repo root; runtime state files (*.db, *.log, *.json
                         state) live here.
  * ``MODELS_DIR``     — trained ML artifacts (*.pkl, ml_meta*.json, ...).
  * ``STRATEGIES_DIR`` — user strategy / scanner JSON configs.

Modules that previously resolved data paths via ``Path(__file__).parent`` now
import the relevant constant from here, so the path no longer depends on the
module's own folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Source package folders that hold importable modules. Order is irrelevant;
# all are made discoverable for the flat absolute-import style.
_SOURCE_DIRS: tuple[str, ...] = (
    "core",
    "execution",
    "data",
    "quant",
    "ml",
    "ui",
    "bridges",
    "tools",
)

# Canonical data locations.
MODELS_DIR: Path = PROJECT_ROOT / "models"
STRATEGIES_DIR: Path = PROJECT_ROOT / "strategies"


def _install() -> None:
    """Prepend each existing source dir to sys.path (idempotent)."""
    for name in _SOURCE_DIRS:
        p = PROJECT_ROOT / name
        if p.is_dir():
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)


_install()
