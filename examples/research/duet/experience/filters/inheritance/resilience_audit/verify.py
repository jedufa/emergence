"""Exploratory comparison and physical memory census of the frozen, full-input runs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path
from struct import unpack_from
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.filters.inheritance import records, resilience, screen
from examples.research.duet.experience.origin_link import forecast
from examples.research.duet.experience.origin_link.trace import require

TABLE = HERE/"census.csv"
PATTERNS = (a.OLDER, a.CURVE, a.GAP)
INDEX = resilience.MODES.index("frozen")


def design():
    sources = {int(x["seed"]): x for x in records.read(resilience.DATA/"states.csv")
               if x["boundary"] == "source"}
    frozen = [r for r in records.read(HERE.parent/"resilience/episodes.csv") if r["arm"] == "frozen"]
    origins = resilience.selected()
    keys = [(s, f) for s in origins for f in [s, *resilience.FUTURES]]
    require(len(keys) == 60 and [(int(r["seed"]), int(r["field"])) for r in frozen] == keys,
            "missing, repeated or misordered run")
    for (seed, field), ep in zip(keys, frozen, strict=True):
        info = origins[seed]
        flagged = any(int(info[k]) for k in resilience.ref.FLAGS)
        success = int(info["alive72000"]) > 0
        group = ("hit" if success else "false_alarm") if flagged else "miss"
        require(not any(int(ep[k]) for k in ("altered", "point_mask", "point_changes",
                                              "up_attempts", "down_attempts")), "unexpected treatment")
        row = dict(seed=seed, field=field, group=group, entrants=int(info["alive57600"]),
                   end_tick=int(ep["end_tick"]), live=int(ep["live"]), births=int(ep["births"]),
                   source_sha256=sources[seed]["sha256"], end_sha256=ep["sha256"])
        require(row["entrants"] == int(sources[seed]["living"]) and
                bool(row["live"]) == bool(row["end_sha256"]), "census metadata")
        yield row, info


def frame(path, digest, step, count):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, "state hash mismatch")
    population = a.census(data, step, count)
    sequences, counts = Counter(), Counter()
    for pair, state, _, history in population.values():
        # Include the widths and all serialized memory alleles, even silent sites.
        sequences.update(pair)
        g = screen.expressed(pair)
        rows = a.unroll(g, len(state), history)
        require(tuple(u.actual for u in rows) == state, "hidden state mismatch")
        seen = {u.oriented for u in rows if u.gain}
        patterns = {i for i, pattern in enumerate(PATTERNS) if pattern in seen}
        require(patterns == forecast.recursive(g, len(state)), "comparison mismatch")
        counts.update(patterns)
        counts["any"] += bool(patterns)
        counts["rise"] += a.RISE in seen
    require(sum(sequences.values()) == 2*count, "strand count")
    # Native header indices kBirthCount, kDeathCount, kMutationCount.
    births, deaths, mutations = unpack_from("<3Q", data, 15*8)
    require(256 + births - deaths == count, "lifecycle totals")
    return sequences, counts, births, mutations


def regenerate(raw):
    previous = None
    for row, info in design():
        folder = raw/str(row["seed"])
        if previous != row["seed"]:
            source, counts, births, mutations = frame(
                folder/"source", row["source_sha256"], 57600, row["entrants"])
            require([counts[i] for i in (0, 1, 2, "any")] ==
                    [int(info[k]) for k in ("prior", "curvature", "two_step", "carriers")],
                    "entry prediction census")
            previous = row["seed"]
        end = folder/f"{row['field']}.{INDEX}"
        sequences, votes = Counter(), Counter()
        require(end.is_file() == bool(row["live"]), "wrong terminal frame set")
        if row["live"]:
            sequences, votes, final_births, final_mutations = frame(
                end, row["end_sha256"], row["end_tick"], row["live"])
            require(final_births-births == row["births"] and final_mutations == mutations,
                    "native birth or mutation count")
            require(sequences.keys() <= source.keys(), "unseen terminal strand")
        yield dict(**row, entry_distinct=len(source), end_distinct=len(sequences),
                   checked_strands=sum(sequences.values()), older=votes[0], curve=votes[1],
                   gap=votes[2], rise=votes["rise"], any_of_three=votes["any"])


def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def summarize():
    rows = records.read(TABLE)
    for (expected, _), row in zip(design(), rows, strict=True):
        require(all(row[k] == str(v) for k,v in expected.items()), "episode metadata")
        n = expected["live"]
        require(int(row["checked_strands"]) == 2*n and
                0 <= int(row["end_distinct"]) <= min(2*n, int(row["entry_distinct"])) and
                (not n or expected["end_tick"] == 72000), "terminal counts")
        any_three = int(row["any_of_three"])
        counts = [int(row[k]) for k in ("older","curve","gap")]
        require(0 <= min(counts) <= max(counts) <= any_three <= min(n, sum(counts))
                and 0 <= int(row["rise"]) <= n, "comparison counts")
    own = [r for r in rows if r["seed"] == r["field"]]
    require(Counter(r["group"] for r in own) == {"hit":9, "miss":1, "false_alarm":2},
            "selection changed")
    survivors = [r for r in own if r["group"] != "false_alarm"]
    older = [r for r in survivors if r["older"] == r["live"] and r["curve"] == "0"]
    curve = [r for r in survivors if r["curve"] == r["live"] and r["older"] == "0"]
    require(all(int(r["live"]) for r in own) and (len(older),len(curve)) == (8,2),
            "different original-field split")
    universal = {}
    for r in own:
        kinds = [name for name in ("older", "curve") if r[name] == r["live"]]
        require(len(kinds) == 1, "missing or ambiguous universal comparison")
        universal[r["seed"]] = kinds[0]
    other = [r for r in rows if r["seed"] != r["field"] and int(r["live"])]
    require(all(r[universal[r["seed"]]] == r["live"] for r in other), "different alternate comparison")
    print("Originally successful origins on their own fields")
    print("Universal C-B", len(older), "Universal A-2B+C", len(curve))
    print("Other surviving fields with the same universal comparison", len(other))
    print("All frozen runs", len(rows), "alive", sum(bool(int(r["live"])) for r in rows),
          "terminal strands", sum(int(r["checked_strands"]) for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", nargs="?", type=Path, help="directory produced by resilience.py --raw")
    args = cli.parse_args()
    if args.raw:
        require(render(list(regenerate(args.raw))) == TABLE.read_bytes(), "changed census")
        print("Verified raw states, hashes, sequence membership and comparison counts.")
    else:
        print("Table and episode checks only. Supply the raw directory to verify states.")
    summarize()
