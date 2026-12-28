"""Materialize a private, deterministic overnight assignment amendment. No execution."""
import argparse
import contextlib
import csv
import hashlib
import io
import os
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
BANDS = tuple(range(1900000000, 1960000000, 10000000))
SPAN = 4096 * 256
EXTRA = 65536
KEY = "duet_overnight_amendment"
SCHEMA = "duet-overnight-conflicts-v1"
# All in-band keys from memory.edge.cases(). Keep the scheduler NumPy-free.
# test_launch checks this against the source generator on the campaign route.
EDGE_KEYS = (1900132295, 1910605353, 1910618465, 1910749230, 1910786052, 1911042398,
             1920166153, 1920553280, 1930444616, 1940063048, 1940241794, 1950604515)
SPARSE_KEYS = tuple(1951000017 + 42131*i for i in range(48))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique(pairs):
    check(len(dict(pairs)) == len(pairs), "duplicate inventory key")
    return dict(pairs)


def read(path):
    inventory = json.loads(path.read_bytes(), object_pairs_hook=unique)
    check(isinstance(inventory, dict) and isinstance(inventory.get("identifiers"), list), "inventory schema")
    check(all(type(k) is int and 0 <= k < 2**32 for k in inventory["identifiers"]), "invalid private identifier")
    return inventory


def public():
    """Recover the original full signed-copy reservation independently of device history."""
    sys.path.insert(0, str(REPO))
    from examples.research.duet.experience import verify_inheritance_studies as audit
    from examples.research.duet.experience.cuda import mission
    from tools.assist.research import DUP, DUET, _fixed_gpu_keys

    with contextlib.redirect_stdout(io.StringIO()):
        prior = audit.assignments()
        prior.update(int(row.split()[i]) for row in mission.historical() for i in (0, 4))
        for name in ("relative", "outcomes"):
            prior.update(map(int, (DUP/name/"seeds.txt").read_text().split()))
        prior.update(_fixed_gpu_keys(prior))
    # These reservations postdate the original signed-copy allocation.
    prior.update(EDGE_KEYS)
    prior.update(SPARSE_KEYS)
    fields = {"seed", "origin", "key", "field", "future", "next"}
    for path in DUET.rglob("*.csv"):
        with path.open(newline="") as stream:
            reader = csv.reader(stream)
            columns = [i for i, k in enumerate(next(reader, [])) if fields.intersection(k.split("_"))]
            for row in reader:
                prior.update(int(row[i]) for i in columns if i < len(row) and row[i].isdigit())
    for path in DUET.rglob("seeds.txt"):
        prior.update(int(k) for k in path.read_text().split() if k.isdecimal())
    return prior


def relevant(keys):
    return {k for k in keys if BANDS[0] <= k < BANDS[-1] + SPAN + EXTRA and k % 10000000 < SPAN + EXTRA}


def recipe(blocked):
    """Replace only collisions, retaining the stage, wave, slot and matched assignments."""
    pairs = []
    for base in BANDS:
        stop = base + SPAN
        tail = (k for k in range(stop, stop + EXTRA) if k not in blocked)
        for old in sorted(k for k in blocked if base <= k < stop):
            new = next(tail, None)
            check(new is not None, "replacement bank exhausted")
            pairs.append([old, new])
    return dict(schema=SCHEMA, span=SPAN, extra=EXTRA, pairs=pairs,
                relevant_sha256=hashlib.sha256(encode(sorted(blocked))).hexdigest())


def validate_frozen(record):
    """Structural check for replay. Live admission also rechecks the full inventory."""
    check(isinstance(record, dict) and set(record) == {"schema", "span", "extra", "pairs", "relevant_sha256"}
          and record["schema"] == SCHEMA and record["span"] == SPAN and record["extra"] == EXTRA,
          "invalid amendment schema")
    sha = record["relevant_sha256"]
    check(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), "digest")
    pairs = record["pairs"]
    check(isinstance(pairs, list), "invalid amendment pairs")
    mapping = {}
    last = -1
    for pair in pairs:
        check(isinstance(pair, list) and len(pair) == 2 and all(type(k) is int for k in pair),
              "invalid assignment pair")
        old, new = pair
        base = old - old % 10000000
        check(base in BANDS and base <= old < base + SPAN and base + SPAN <= new < base + SPAN + EXTRA,
              "assignment outside matching bank")
        check(old > last and new > mapping.get(last, -1), "unordered or duplicate assignment")
        mapping[old] = new
        last = old
    return mapping


def admit(inventory, historical):
    private = relevant(inventory["identifiers"])
    prior = relevant(historical)
    blocked = private | prior
    if KEY not in inventory:
        for group in (private, prior):
            collisions = [k for k in group if k % 10000000 < SPAN]
            if collisions:
                raise ValueError(f"prior identifier overlaps registered band: {min(collisions)}")
        return {}
    check(inventory["identifiers"], "missing local inventory")
    record = inventory[KEY]
    mapping = validate_frozen(record)
    check(encode(record) == encode(recipe(blocked)), "stale or modified assignment amendment")
    check(blocked.isdisjoint(mapping.values()), "replacement collision")
    return mapping


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inventory", type=Path, help="complete local identifiers JSON")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path, help="new private amended inventory, outside the checkout")
    mode.add_argument("--verify", action="store_true", help="recheck existing amended inventory")
    args = cli.parse_args()
    inventory = read(args.inventory)
    check(inventory["identifiers"], "missing local inventory")
    history = public()
    private = relevant(inventory["identifiers"])
    if args.write:
        check(KEY not in inventory, "start from original, unamended inventory")
        check(not args.write.resolve().is_relative_to(REPO), "keep private inventory outside the checkout")
        inventory[KEY] = recipe(relevant(history) | private)
    else:
        check(KEY in inventory, "missing explicit amendment")
    mapping = admit(inventory, history)
    if args.write:
        with open(args.write, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(encode(inventory) + b"\n")
    print(json.dumps(dict(schema=SCHEMA, assigned=SPAN * len(BANDS), replaced=len(mapping),
                          private_collisions=len(private.intersection(mapping)),
                          by_band=[sum(b <= k < b + SPAN for k in mapping) for b in BANDS],
                          status="written" if args.write else "verified", gpu_execution=False),
                     sort_keys=True))


if __name__ == "__main__":
    main()
