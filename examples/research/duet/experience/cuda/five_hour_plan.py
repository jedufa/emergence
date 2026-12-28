"""Materialize paired Duet assignments without dispatching a CUDA job."""

from hashlib import sha256
from itertools import islice
from pathlib import Path

import mission
from examples.research.duet.experience import verify_inheritance_studies as audit

COHORT_SIZES = {"small": (8192, 4096), "medium": (16384, 8192), "full": (32768, 16384)}
INTERVENTIONS = ((0, 4), (0, 4, 2), (0, 4))
PILOT_FOUNDERS = 512


def unused_keys(study, reserved):
    used = set(reserved)
    counter = 0
    while True:
        digest = sha256(f"duet-five-hour-v1/{study}/{counter}".encode()).digest()
        key = int.from_bytes(digest[:4], "big")
        counter += 1
        if key not in used:
            used.add(key)
            yield key


def assignments(keys, founders):
    for _ in range(founders):
        seed, *fields = islice(keys, 5)
        for mode, interventions in enumerate(INTERVENTIONS):
            for field in fields:
                for intervention in interventions:
                    yield f"{seed} {mode} 0 {intervention} {field} 57600 14400"


def audited_keys(study):
    """Reserve disjoint streams at full tier before choosing an execution tier."""
    audit.check_manifest()
    audit.protocols()
    reserved = audit.assignments()
    duplication = Path(__file__).resolve().parents[1] / "duplication"
    for study_dir in ("relative", "outcomes"):
        reserved.update(map(int, (duplication / study_dir / "seeds.txt").read_text().split()))
    reserved.update(2251000001 + i * 15013 for i in range(100000))
    for row in mission.historical():
        fields = row.split()
        reserved.update((int(fields[0]), int(fields[4])))
    # Exclude whole namespace ranges from the original mission and its dry run.
    blocks = ((2538000000, 2539000000), (2638000000, 2639000000), (2738000000, 2739000000))
    stream = (
        key
        for key in unused_keys(study, reserved)
        if not any(start <= key < end for start, end in blocks)
    )
    primary, replication = COHORT_SIZES["full"]
    keys = {
        "calibration": list(islice(stream, PILOT_FOUNDERS * 5)),
        "primary": list(islice(stream, primary * 5)),
        "replication": list(islice(stream, replication * 5)),
    }
    audit.check_proposal((key for group in keys.values() for key in group), reserved)
    return keys
