"""Recount archived CPU controls by founder, without simulating or pooling with ERG.

Both CPU studies keep the original food field. The linkage table reuses the
1,024 origins in no_new, so only its *_original columns belong in that join.
"""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "duplication/data/panel.csv": "45e8f5b065f69028147a85ca6766134dbc2149cd3abe2e2d87ca8bb8231101be",
    "origin_link/no_new/data/origins.csv": "99d37bca17b859dde4800c13c1b75bcf3c070afc75e7598edd810214e24381b1",
    "linkage/data/origins.csv": "91acadc13988278a7d6a45550f0c6d0d0540e25847e306c1b9c36dbd4e60bd8b",
}
MODES = ("blank", "copy", "fresh")


def load(name, expected):
    raw = (ROOT / name).read_bytes()
    if sha256(raw).hexdigest() != PANELS[name]:
        raise ValueError(f"{name}: historical digest mismatch")
    rows = list(csv.DictReader(StringIO(raw.decode("ascii"))))
    actual = [(int(r["seed"]), int(r.get("mode", 0))) for r in rows]
    if actual != expected:
        raise ValueError(f"{name}: missing, duplicated or reordered assignment")
    return rows


def positive(rows, column):
    return {int(r["seed"]) for r in rows if int(r[column]) > 0}


def paired(assigned, control, treatment):
    """Count even founders that failed before challenge entry."""
    return dict(retained=len(control & treatment), gains=len(treatment - control),
                losses=len(control - treatment), neither=len(assigned - (control | treatment)))


def patterns(assigned, sets):
    """Exclusive intersections, including empty cells, in blank/copy/fresh order."""
    counts = {}
    for mask in range(8):
        selected = [k for i, k in enumerate(MODES) if mask & (1 << i)]
        group = assigned
        for k in MODES:
            group = group & sets[k] if k in selected else group - sets[k]
        counts["+".join(selected) or "none"] = len(group)
    return counts


def growth(seeds):
    rows = load("duplication/data/panel.csv", [(s, m) for s in seeds for m in range(3)])
    assigned = set(seeds)
    entry, intact, third, removed, modes = {}, {}, {}, {}, {}
    for i, mode in enumerate(MODES):
        arm = rows[i::3]
        entry[mode] = positive(arm, "active")
        intact[mode] = positive(arm, "normal_active")
        third[mode] = positive(arm, "third_active")
        removed[mode] = positive(arm, "remove_active")
        if not (intact[mode] | third[mode] | removed[mode]) <= entry[mode]:
            raise ValueError(f"{mode}: survivor without challenge entry")
        modes[mode] = dict(entrants=len(entry[mode]), survivors=len(intact[mode]),
                           lag3=paired(assigned, intact[mode], third[mode]),
                           withdrawal=paired(assigned, intact[mode], removed[mode]),
                           lost_lag3_retained_withdrawal=len((intact[mode] - third[mode]) & removed[mode]))
    # A founder success here means success under at least one of the two rules.
    baseline = intact["copy"] | intact["fresh"]
    return dict(assigned=len(assigned), by_mode=modes,
                entry_patterns=patterns(assigned, entry), survivor_patterns=patterns(assigned, intact),
                copy_or_fresh=dict(survivors=len(baseline),
                                   lag3=paired(assigned, baseline, third["copy"] | third["fresh"]),
                                   withdrawal=paired(assigned, baseline, removed["copy"] | removed["fresh"])))


def original_field(seeds):
    expected = [(s, 0) for s in seeds]
    scoring = load("origin_link/no_new/data/origins.csv", expected)
    linkage = load("linkage/data/origins.csv", expected)
    assigned = set(seeds)
    entry = positive(scoring, "at57600")
    intact = positive(scoring, "frozen")
    if entry != positive(linkage, "entered") or intact != positive(linkage, "whole_original"):
        raise ValueError("The two 1,024-origin tables disagree on entry or intact survival")
    third = positive(scoring, "third")
    fourth = positive(scoring, "fourth")
    exchange = positive(linkage, "rows_original")
    if not (intact | third | fourth | exchange) <= entry:
        raise ValueError("Original-field survivor without entry")
    changed = positive(scoring, "third_altered") & positive(scoring, "fourth_altered")
    return dict(assigned=len(assigned), entrants=len(entry), survivors=len(intact),
                lag3=paired(assigned, intact, third), lag4=paired(assigned, intact, fourth),
                exchange=paired(assigned, intact, exchange), lag3_treatment_vs_lag4_control=paired(assigned, fourth, third),
                lag4_survivors_with_score_changes_in_both_branches=len(fourth & changed),
                lost_lag3_retained_lag4_and_exchange=len((intact - third) & fourth & exchange))


def analyze():
    growth_keys = [3950000034 + 16249 * i for i in range(512)]
    original_keys = [3860000059 + 9791 * i for i in range(1024)]
    # cuda/mission.py panel(8192, dry=True). Reuse across roles is possible.
    founders = [2738000000 + (717217 * i + 18941) % 1000000 for i in range(8192)]
    fields = [2738500000 + i for i in range(8192)]
    if len(set(founders)) != len(founders) or len(set(fields)) != len(fields):
        raise ValueError("Duplicate rehearsal identifier within a role")
    cpu = set(growth_keys) | set(original_keys)
    if len(cpu) != 1536 or cpu.intersection(founders) or cpu.intersection(fields):
        raise ValueError("Historical CPU keys overlap one another or the rehearsal recipe")
    return dict(source_sha256=dict(PANELS), growth=growth(growth_keys),
                original_field=original_field(original_keys),
                rehearsal=dict(founders=len(founders), fields=len(fields), historical_overlap=0,
                               cross_role_overlap=len(set(founders) & set(fields)),
                               same_index_overlap=sum(a == b for a, b in zip(founders, fields, strict=True))))


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
