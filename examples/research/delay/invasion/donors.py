"""Audit the two supplied chromosomes against the earlier wiring.csv census."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re


def audit(path):
    counts, origins = Counter(), {}
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != 44 or header[:4] != ["seed", "tick", "uid", "exact"]:
            raise ValueError("unexpected census")
        for row in reader:
            if row[1] != "5400" or row[3] != "1":
                continue
            index, remainder = divmod(int(row[0]) - 450000011, 2027)
            if remainder or not 0 <= index < 128:
                raise ValueError("unexpected timing origin")
            if index % 2 or row[4:24] != row[24:]:
                continue
            copy = tuple(map(int, row[4:24]))
            counts[copy] += 1
            origins.setdefault(copy, set()).add(int(row[0]))
    top = sorted(counts, key=lambda x: (-counts[x], x))[:2]
    source = Path(__file__).with_name("competition.cpp").read_text()
    expected = [tuple(map(int, values.split(","))) for values in
                re.findall(r"constexpr Copy (?:first|second) = \{([^}]*)\};", source)]
    if not top or top != expected or [counts[c] for c in top] != [291, 200]:
        raise ValueError("census and supplied chromosomes disagree")
    return [(counts[c], sorted(origins[c]), c) for c in top]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("census", type=Path)
    for count, seeds, copy in audit(p.parse_args().census):
        print(count, seeds, copy)
