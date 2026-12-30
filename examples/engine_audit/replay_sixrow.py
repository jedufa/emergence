"""Recheck the published six-row survival counts on the historical CPU route.

Run python -m examples.engine_audit.replay_sixrow --panel --workers 2
to include all 1,024 paired origins. The default checks four short traces.
This is a reproduction on the original engine. No qualification is assigned.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import sys

from examples.research.duet.sixrow import contract, pilot, recurrence_scale, runner

# SIXROW_SELF_CONNECTIONS_1024_CAUSALITY_20261229.md, steps 1 and parity.
SOURCE = "e9ee963e04ed66dcba91a709dd19479719a8d2cc7995b65e378fe601766a8ca4"
PREFIXES = {False: ["764c721b", "9670ae47"], True: ["4db8c965", "26161e2a"]}
# survivors without and with self-connections, then paired wins, ties, losses.
EXPECTED = {
    0: (1024, 1024, 0, 1024, 0),
    256: (1024, 1024, 0, 1024, 0),
    512: (818, 971, 183, 811, 30),
    1024: (532, 741, 331, 571, 122),
    2048: (491, 718, 348, 555, 121),
    4096: (75, 156, 136, 833, 55),
}


def _run(lib, origins, enabled, ticks, workers):
    request = contract.make_request(
        origins=origins, horizon_ticks=ticks[-1], arms=["active"], rows=6, init_rows=2,
        field_seed=pilot.DEFAULT_FIELD_SEED, schedule_seed=pilot.DEFAULT_SCHEDULE_SEED,
        schedule=dict(pilot.DEFAULT_SCHEDULE), ecology=dict(pilot.DEFAULT_ECOLOGY),
        self_connections=enabled, input_mode="native_energy", growth_mode="silent_copy",
        batch_width=min(32, len(origins)), dispatch_ticks=64, backend="cpu",
        workers=workers, sample_horizons=ticks, sample_size=0,
    )
    contract.validate_request(request)
    timing = dict(setup=0.0, upload=0.0, execution=0.0, download=0.0, verification=0.0)
    result, _, _ = recurrence_scale._run_staged_panel(
        lib, request, source=SOURCE, sample_horizons=ticks,
        default_sample_size=0, timing=timing,
    )
    return result


def _counts(pairs):
    return (sum(a for a, _ in pairs), sum(b for _, b in pairs),
            sum(a < b for a, b in pairs), sum(a == b for a, b in pairs),
            sum(a > b for a, b in pairs))


def replay(lib, full, workers):
    origins = recurrence_scale.build_fresh_origins()
    result = {"source_sha256": SOURCE, "backend": "cpu", "full_panel": full, "terminal": {}}
    for enabled in (False, True):
        m = _run(lib, origins[:2], enabled, [0, 256, 288], 1)
        digests = [m[o][288]["digest"] for o in origins[:2]]
        result["terminal"][str(enabled)] = digests
        if [d[:8] for d in digests] != PREFIXES[enabled]:
            raise ValueError(f"published prefix mismatch for self_connections={enabled}: {digests}")
    if full:
        pairs = {tick: [] for tick in EXPECTED}
        digest = sha256()
        for start in range(0, len(origins), 32):
            subset = origins[start:start + 32]
            a, b = [_run(lib, subset, enabled, list(EXPECTED), workers) for enabled in (False, True)]
            for origin in subset:
                for tick in EXPECTED:
                    x, y = a[origin][tick], b[origin][tick]
                    pairs[tick].append((not x["extinct"], not y["extinct"]))
                    for obs in (x, y):
                        digest.update(bytes.fromhex(obs["digest"]))
            print(f"Checked {start + len(subset)} paired origins", file=sys.stderr, flush=True)
        counts = {tick: _counts(rows) for tick, rows in pairs.items()}
        if counts != EXPECTED:
            raise ValueError(f"published survival or paired counts differ: {counts}")
        result.update(survival_and_pairs=counts, ordered_state_digest_sha256=digest.hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--panel", action="store_true")
    args = parser.parse_args()
    if contract.source_sha256() != SOURCE:
        raise ValueError("the available six-row sources differ from the study")
    with runner._compiled_session(False, timeout=600) as (lib, build, _):
        result = replay(lib, args.panel, args.workers)
    if contract.source_sha256() != SOURCE:
        raise ValueError("the six-row sources changed during replay")
    result["cpu_build_sha256"] = build
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
