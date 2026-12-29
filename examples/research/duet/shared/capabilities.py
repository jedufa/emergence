"""Read-only research capabilities. Admission always requires a fresh check."""
import json
from pathlib import Path


def capabilities():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
