"""All paths are relative to the standalone checkout, regardless of launch directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
