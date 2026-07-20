"""Hugging Face Spaces entrypoint for sceneiq."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
