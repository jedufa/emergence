"""Read-only forensic checks for a historical W32 request or exact-state bank.

Run as python -m examples.engine_audit.reconcile. Bank inputs must be trusted
local files with original capture artifacts available. This emits a comparison
sidecar, never a new authority or a replacement for a historical identity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct

EXAMPLE = (Path(__file__).resolve().parents[2] /
           "_spec/campaigns/v1/eiel_science_request_v1/examples" /
           "EIEL_SCIENCE_REQUEST_V1_selection_window_w32_b1024_example.json")
EXAMPLE_SHA = "22c0859df66c4af6930c7e11e2cf17510e0e219f3fe30a8ccafd72699b98997f"


def selection_design():
    """Compare nominal treatments to distinct time-dependent economic laws."""
    from examples.research.selection_window_design import audit

    raw = EXAMPLE.read_bytes()
    if sha256(raw).hexdigest() != EXAMPLE_SHA:
        raise ValueError("the archived design changed, review before reanalysis")
    request = json.loads(raw)
    dimensions = request["dimensions"]
    controls = request["world_template"]["controls"]
    nominal = controls["reproduction.energy_threshold"]
    cost = controls["reproduction.energy_cost"]
    base_growth = controls["environment.resource.growth_base"]
    q16 = round(65536 * controls["environment.resource.multiplier"])
    pressure = dimensions["pressure_intensity"]
    historical = [max(1, int(nominal * p)) for p in pressure]
    revised = [max(cost + 1, int(nominal * p) if p else nominal) for p in pressure]
    groups = {}
    for family, levels in (("historical", historical), ("revised", revised)):
        counts = Counter()
        for row in product(*dimensions.values()):
            d = dict(zip(dimensions, row, strict=True))
            step = d["mutation_step"] if d["mutation_enabled"] else None
            before, after = levels[0], levels[pressure.index(d["pressure_intensity"])]
            switch = d["pressure_onset"] if before != after else 0
            counts[d["seed"], step, switch, after] += 1
        groups[family] = {
            "thresholds": levels, "thresholds_at_or_below_cost": sum(v <= cost for v in levels),
            "distinct_law_and_seed_groups": len(counts),
            "repeated_assignments": counts.total() - len(counts),
            "group_size_histogram": dict(sorted(Counter(counts.values()).items())),
        }
    return {
        "input_sha256": EXAMPLE_SHA, "nominal": audit(request), "pressure": pressure,
        "historical_base_increment": (base_growth * q16) // 65536,
        "revised_base_expected_increment": base_growth * q16 / 65536,
        "birth_energy_balance": {"historical": 80 - 2 * cost, "revised": 0},
        "groups": groups,
        "scope": "design only, before terrain, capacity, waste and realized exposure",
        "independent_outcome_count": None,
    }


def _alleles(genome):
    values = struct.unpack("<224b32h", genome)
    return list(zip(values[:112] + values[224:240], values[112:224] + values[240:]))


def midpoint(a, b):
    """Integer division toward zero, including the negative odd-sum boundary."""
    return ((a + b) // 2) if a + b >= 0 else -(-(a + b) // 2)


def compare_genomes(left, right):
    """Separate allele displacement from expression and phased identity.

    Within-locus sorting gives the minimum L1 pairing for diploid genotypes.
    Keep policy and trait units separate. Linkage is retained in the full ID.
    """
    pairs = list(zip(_alleles(left), _alleles(right), strict=True))
    result = {}
    for name, loci in (("policy", pairs[:112]), ("traits", pairs[112:])):
        result[name] = {
            "changed_unphased_loci": sum(sorted(x) != sorted(y) for x, y in loci),
            "allele_l1": sum(abs(a - b) for x, y in loci
                             for a, b in zip(sorted(x), sorted(y), strict=True)),
            "changed_expressed_loci": sum(midpoint(*x) != midpoint(*y) for x, y in loci),
        }
    return result


def reconcile_bank(pointer, policy, traits):
    from eiel_composition.exact_natural_source_state_v1 import load_and_authenticate_source_state_bank_v1
    from emergence_contracts import tracked_genotype_state_id_v1, tracked_genotype_state_id_v2
    from emergence_contracts.exact_natural_source_state import full_genome_bytes_v1

    if (not policy and not traits) or any(
        len(set(loci)) != len(loci) or any(type(i) is not int or i < 0 or i >= limit for i in loci)
        for loci, limit in ((policy, 112), (traits, 16))
    ):
        raise ValueError("supply the exact non-repeated policy and trait loci in original order")
    bank, binding = load_and_authenticate_source_state_bank_v1(pointer)
    rows, collisions = [], defaultdict(set)
    for ref in bank["refs"]:
        data = full_genome_bytes_v1(ref)
        mask = dict(policy_loci=policy, trait_loci=traits)
        old = tracked_genotype_state_id_v1(data, **mask)
        revised = tracked_genotype_state_id_v2(data, **mask)
        observed = ref["tracked_genotype_state_id"]
        # Never back-solve loci or substitute another agent for an ambiguous ID.
        if observed not in (old, revised):
            raise ValueError("stored projection is missing or disagrees with supplied loci")
        polarity = midpoint(*_alleles(data)[112])
        rows.append({
            "ref_id": ref["ref_id"], "genome_state_id": ref["genome_state_id"],
            "stored_mode": "v1" if observed == old else "v2",
            "legacy_id": old, "revised_id": revised,
            "trait0_expressed": polarity, "trait0_negative": polarity < 0,
        })
        collisions[old].add(revised)
    genomes = {r["ref_id"]: full_genome_bytes_v1(r) for r in bank["refs"]}
    reference = rows[0]["ref_id"]
    for row in rows:
        row["distance_from_reference"] = compare_genomes(genomes[reference], genomes[row["ref_id"]])
    return {
        "source_bank_sha256": binding["bank_sha256"], "file_sha256": binding["file_sha256"],
        "policy_loci": list(policy), "trait_loci": list(traits), "reference": reference,
        "legacy_splits": {k: sorted(v) for k, v in collisions.items() if len(v) > 1},
        "rows": rows, "replaces_original": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selection")
    bank = commands.add_parser("bank")
    bank.add_argument("bank", type=Path)
    bank.add_argument("--file-sha256", required=True)
    bank.add_argument("--bank-sha256", required=True)
    bank.add_argument("--policy", type=int, nargs="+", default=[])
    bank.add_argument("--traits", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.command == "selection":
        result = selection_design()
    else:
        result = reconcile_bank({
            "path": str(args.bank), "file_sha256": args.file_sha256,
            "bank_sha256": args.bank_sha256,
        }, args.policy, args.traits)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
