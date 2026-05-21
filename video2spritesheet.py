"""Compatibility entrypoint for the Agent Sprite Forge video-motion processor."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    script = Path(__file__).resolve().parent / "skills" / "generate2dsprite" / "scripts" / "video2spritesheet.py"
    if not script.exists():
        raise FileNotFoundError(f"Agent Sprite Forge video processor not found: {script}")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
