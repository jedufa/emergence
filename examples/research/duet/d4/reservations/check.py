"""Verify the frozen D4 CPU plans and emit exclusions for Assist on other tracks."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, help="trusted Emergence checkout before D4 inclusion")
    args = parser.parse_args()
    # Use the other track's own planner, schedules and tables when checking it.
    root = args.against.resolve() if args.against else HERE.parents[4]
    if not (root / "tools/assist/research.py").is_file():
        parser.error("missing Assist planner")
    sys.path.insert(0, str(root))
    from tools.assist.research import check_public, design, load, verify

    keys = set()
    for cohort, count in (("pilot", 16), ("discovery", 64), ("replication", 64)):
        folder = HERE / cohort
        spec = load(folder / "spec.json")
        verify(folder, spec)
        seeds, fields, arms = design(spec)
        if (spec["name"] != "d4-" + cohort or spec["backend"] != "cpu"
                or len(seeds) != count or len(set(seeds) | set(fields)) != 2 * count
                or list(arms) != ["baseline", "regeneration", "hidden", "combined"]
                or (spec["prefix"], spec["ticks"]) != (57600, 14400)):
            parser.error(f"unexpected {cohort} design")
        if not keys.isdisjoint(seeds) or not keys.isdisjoint(fields):
            parser.error(f"repeated founder or field in {cohort}")
        keys.update(seeds, fields)
    if args.against:
        check_public(keys)
    print(*sorted(keys), sep="\n")


if __name__ == "__main__":
    main()
