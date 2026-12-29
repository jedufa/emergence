"""Verify the additional D4 CPU reservations and print their 4,096 exclusions."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def block(index):
    offset = 128 * index * 14983
    return dict(name=f"d4-b{index + 1:02d}", backend="cpu", founders=128,
                first=1160100749 + offset, field_first=1345010671 + offset, stride=14983,
                prefix=57600, ticks=14400, arms=["combined", "rotating_scattered"],
                contrasts=[["rotating_scattered", "combined"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, help="trusted checkout without these 16 blocks")
    args = parser.parse_args()
    root = args.against.resolve() if args.against else HERE.parents[4]
    if not (root / "tools/assist/research.py").is_file():
        parser.error("missing Assist planner")
    sys.path.insert(0, str(root))
    from tools.assist.research import check_public, design, load, verify

    previous = set()
    for name in ("pilot", "discovery", "replication"):
        folder = HERE.parent / "reservations" / name
        spec = load(folder / "spec.json")
        verify(folder, spec)
        founders, fields, _ = design(spec)
        previous.update(founders, fields)

    proposed = set()
    for index in range(16):
        spec = block(index)
        # Assist regenerates all three files, including the specification itself.
        verify(HERE / spec["name"].removeprefix("d4-"), spec)
        founders, fields, _ = design(spec)
        proposed.update(founders, fields)
    if len(previous) != 288 or len(proposed) != 4096 or not previous.isdisjoint(proposed):
        parser.error("D4 identifier collision or count mismatch")
    if args.against:
        check_public(proposed)
    print(*sorted(proposed), sep="\n")


if __name__ == "__main__":
    main()
