"""Repro A09-005b: _apply_bank_state catches and silently swallows its own
CheckpointStrictError('bank_state _Hmem sha256 mismatch'), leaving GRU memory
stale/uninitialized; and _apply_runner_state's CheckpointStrictError is also
swallowed by checkpoint_bundle_v2_apply.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "engine") not in sys.path:
    sys.path.insert(0, str(REPO / "engine"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from engine.simulation import checkpoint_bundle_v2 as cbv2


def main() -> None:
    sentinel = torch.full((2, 4), 7.5, dtype=torch.float32)
    sim = SimpleNamespace(_Hmem=sentinel.clone(), _gru_inited=True, _gru_hidden=4, device="cpu")
    bad_bank_state = {
        "schema_version": "bank_state_v1",
        "_gru_inited": True,
        "_gru_hidden": 4,
        "_Hmem": {
            "data_hex": np.zeros((2, 4), dtype=np.float32).tobytes().hex(),
            "sha256": "0" * 64,  # guaranteed mismatch
            "dtype": "float32",
            "shape": [2, 4],
        },
    }
    cbv2._apply_bank_state(sim, bad_bank_state)
    out = {
        "exception_raised": False,
        "hmem_silently_left_at_sentinel": bool(torch.equal(sim._Hmem, sentinel)),
        "expected_data_sha256": hashlib.sha256(np.zeros((2, 4), dtype=np.float32).tobytes()).hexdigest(),
        "supplied_bad_sha256": "0" * 64,
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
