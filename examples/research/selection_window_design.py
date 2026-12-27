"""Audit the archived W32 selection-window example without modifying its identity.

The keys below describe nominal interventions. They do not prove that the engine
ever encounters a situation where two different interventions differ.
"""
import json
from collections import Counter
from itertools import product
from pathlib import Path


def audit(example):
    dimensions = example["dimensions"]
    controls = example["world_template"]["controls"]
    schedule = controls["selection.pressure"]["schedule"]
    if (set(dimensions) != {"pressure_onset", "pressure_intensity", "mutation_enabled",
                            "mutation_step", "seed"}
            or schedule != {"kind": "step_absolute_tick", "onset_tick": "${pressure_onset}",
                            "baseline": 0.0}
            or controls["selection.pressure"]["value"] != "${pressure_intensity}"
            or controls["mutation.enabled"] != "${mutation_enabled}"
            or controls["mutation.step"] != "${mutation_step}"
            or controls["mutation.rate"] <= 0):
        raise ValueError("expected the public selection-window design")
    profiles = example["world_template"]["initialization"]["exact_founder_composition"]
    counts = Counter()
    for row in product(*dimensions.values()):
        values = dict(zip(dimensions, row, strict=True))
        pressure = values["pressure_intensity"]
        onset = values["pressure_onset"] if pressure else 0
        step = values["mutation_step"] if values["mutation_enabled"] else None
        counts[values["seed"], onset, pressure, step] += 1
    return {
        "requested": counts.total(), "distinct_interventions_including_seed": len(counts),
        "seed_blocks": len(set(dimensions["seed"])),
        "redundant_rows": counts.total() - len(counts),
        "profile_count": len({p["founder_profile_id"] for p in profiles if p["count"]}),
        "multiplicity_histogram": dict(sorted(Counter(counts.values()).items())),
    }


if __name__ == "__main__":
    path = (Path(__file__).resolve().parents[2] /
            "_spec/campaigns/v1/eiel_science_request_v1/examples" /
            "EIEL_SCIENCE_REQUEST_V1_selection_window_w32_b1024_example.json")
    print(json.dumps(audit(json.loads(path.read_text())), indent=2))
