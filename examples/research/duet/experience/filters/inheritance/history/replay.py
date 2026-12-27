"""Reproduce the first intact success on a changed food field, starting at tick zero."""
import argparse
from collections import Counter
import csv
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance import screen as s
from examples.research.duet.experience.filters.inheritance.check import verify as v
from examples.research.duet.experience.filters.inheritance.ancestry.verify import motifs
from examples.research.duet.experience.origin_link import trace as t
from examples.research.duet.experience.origin_link.trace import require

FIELD = 4200141096
CHILD = 171459
EDGE = ("edge", 3, 0)
DATA = HERE.parent/"data"


def customize(cu, level, opening, alt):
    # Reuse the recorder only. Remove the entire input, edit and re-expression
    # block from the disposable copy. The native state simply keeps evolving.
    v.setup.customize(cu, level, opening, alt)
    p = opening.parent/"filters/inheritance/check/observe.cpp"
    text = p.read_text()
    text = text[:text.index("    // Apply the published list")] + f'''
    const Habitat field({FIELD}u, interleaved, 2, limit, 60);
    record(*z, "census0");
''' + text[text.index("    auto* births ="):]
    text = v.build.replace(p, text, '    source.pool = true;', """
    source.pool = true;
    source.recorder.events = std::fopen("early", "wbx");
    assert(source.recorder.events);""")
    text = v.build.replace(p, text, '    source.pool = false;', """
    if (std::fclose(source.recorder.events)) return 3;
    source.recorder.events = nullptr;
    source.pool = false;""")
    p.write_text(v.build.replace(p, text, 'tape, env, "hard"', 'tape, field, "hard"'))


def generate(root):
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe = v.build.build(Path(work), "alt", v.HERE/"observe.cpp", customize=customize)
        with (root/"windows").open("x") as out, (root/"lengths").open("x") as err:
            subprocess.run([exe], cwd=root, stdin=subprocess.DEVNULL, stdout=out, stderr=err, check=True)


def archived(path):
    with path.open(newline="") as src:
        return [r for r in csv.DictReader(src) if r["arm"] == "intact"]


def match(root):
    records = archived(DATA/"unedited.csv")
    require([int(r["field"]) for r in records] == [v.SEED]+[4200000007+10853*i for i in range(512)],
            "incomplete field list")
    winners = [r for r in records[1:] if int(r["live"])]
    row = winners[0]
    require(int(row["field"]) == FIELD and len(winners) == 24 and not int(records[0]["live"]),
            "different first success or panel")
    windows = [[v.PREFIX, *r] for r in v.rows(root/"windows")]
    require(len(windows) == 28 and [v.follow.HEADER, *windows[:24]] == v.rows(DATA/"development.csv")
            and v.digest(root/"prefix") == v.PREFIX and v.digest(root/"source") == v.ENTRY
            and v.digest(root/"census0") == v.ENTRY, "different source")
    block = "".join(",".join(r)+"\n" for r in windows[24:])
    require(sha256(block.encode()).hexdigest() == row["windows"]
            and v.digest(root/"census4") == row["sha256"], "challenge windows or endpoint")
    challenge = ",".join(v.follow.HEADER)+"\n"+block
    raw = [dict(zip(v.follow.HEADER, r, strict=True)) for r in windows]
    for k in ("births", "decisions", "point_changes", "up_attempts", "down_attempts", "altered"):
        require(sum(int(r[k]) for r in raw[24:]) == int(row[k]), k)
    return raw, challenge, dict(field=FIELD, seed=v.SEED, original_extinct=int(records[0]["end_tick"]),
                     intact_successes=len(winners), intact_failures=len(records)-1-len(winners),
                     windows_sha256=row["windows"], endpoint_sha256=row["sha256"])


def initialize(root, raw, receipt):
    # Rebuild the ancestry of every entry copy from empty founder strands.
    births = {}
    current = set(range(1, 257))
    for tick, _, uid, x, y, kind, _, _, _ in t.EVENT.iter_unpack((root/"early").read_bytes()):
        require(0 <= tick < 57600, "early timing")
        if kind == 1:
            current.remove(uid)
        else:
            require(kind == 2 and 0 < x < y < uid and uid not in births and
                    x in current and y in current, "early event")
            current.add(uid)
            births[uid] = tick, x, y
    entry = v.a.census((root/"source").read_bytes(), 57600, 512)
    require(current == entry.keys() and len(births) == sum(int(r["births"]) for r in raw[:24]),
            "developmental births")
    cache, origin, rows = t.trace(births, {57600: entry})
    receipt.update(early_births=len(births), early_transmissions_recomputed=len(rows))
    live = {}
    for uid, (pair, _, age, _) in entry.items():
        require(57600-age == births[uid][0]+1, "entry age")
        copies = [v.Strand(cache[uid, h], (uid, h), 0, frozenset(), frozenset()) for h in (0, 1)]
        require([q.wire() for q in copies] == pair, "entry alleles from founders")
        live[uid] = 57600-age, copies
    return live, origin


def describe(pair):
    g = t.express([q.genome for q in pair])
    units = v.a.unroll(g, max(q.genome.n for q in pair), ())
    return dict(widths=[q.genome.n for q in pair], alleles=[q.wire()[1] for q in pair],
                taps=[u.taps for u in units], gains=[u.gain for u in units])


def birth(tick, ids, donors, copies, origin):
    before, after = describe(donors), describe(copies)
    changes = s.difference([q.wire() for q in donors], [q.wire() for q in copies])
    require(tick == 57600 and ids == [(170573, 1), (170807, 0)] and
            changes == [(1, s.INDEX[EDGE], 0, 1)] and before["taps"][3] == (0,-2,1) and
            after["taps"][3] == (0,-1,1) and motifs(copies)["both"], "different focal birth")
    ordered = t.OLD+list(t.layout(donors[1].genome.n)[22:])
    block, lane = divmod(ordered.index(EDGE), 4)
    word = t.draws(t.key(tick), 0x71cf03, CHILD, 1, block)[lane]
    require(word % 1024 < 8 and word & 1024, "mutation draw")
    return dict(completed=tick+1, child=CHILD, donors=ids, founders_and_depth=[origin[k] for k in ids],
                mutation_word=word,
                changes=changes, site=t.label(EDGE), inherited=before, newborn=after)


def sample(step, live, family, via, counts):
    obs = Counter()
    ancestors = Counter()
    for uid, (_, pair) in live.items():
        copies = [via.get((uid, h)) for h in (0, 1)]
        positive = [q.genome.tag.get(EDGE) == (CHILD, 1) for q in pair]
        require(all(not pos or copies[h] == 1 and pair[h].genome.values[EDGE] > 0
                    for h, pos in enumerate(positive)), "unlinked edge")
        require(copies == [None, None] or uid in family, "unrelated carrier")
        expression = motifs(pair)
        obs.update(copy0=copies.count(0), copy1=copies.count(1), continuous=sum(positive),
                   carriers=any(positive), both_and_carrier=any(positive) and expression["both"],
                   unchanged=sum(EDGE in q.retained for q in pair))
        obs.update(expression)
        ancestors.update(q.start for q in pair)
    return dict(tick=step, live=len(live), births=counts["newborns"], family=len(family),
                entry_copies=len(ancestors), **obs), ancestors


def audit(root, output):
    raw, challenge, receipt = match(root)
    live, origin = initialize(root, raw, receipt)
    family, via = set(), {}
    counts = Counter()
    window_counts = Counter()
    timeline = []
    events = iter(t.EVENT.iter_unpack((root/"events").read_bytes()))
    event = next(events, None)
    last = 57600
    low = len(live)
    milestone = {}
    with (root/"offspring").open("rb") as tape:
        # Event dates from the first inspection plus regular samples.
        extra = (57601, 57609, 58005, 58411, 59050, 59466)
        for step in sorted((*extra, *range(57600, 72001, 300))):
            while event and event[0] < step:
                tick, _, uid, x, y, kind, _, _, _ = event
                require(last <= tick, "event ordering")
                if kind == 1:
                    live.pop(uid)
                    family.discard(uid)
                    for h in (0, 1):
                        via.pop((uid, h), None)
                    counts["deaths"] += 1
                    if uid == CHILD:
                        milestone["child_absent"] = tick+1
                else:
                    require(kind == 2, "event kind")
                    v.offspring(tape, tick, uid, (x, y), live, counts)
                    window_counts["births"] += 1
                    bits = reduce(xor, t.draws(t.key(tick), 0x71cf02, uid))
                    ids = [(x, bits & 1), (y, (bits >> 1) & 1)]
                    copies = live[uid][1]
                    if uid == CHILD:
                        donors = [live[u][1][h] for u, h in ids]
                        receipt["birth"] = birth(tick, ids, donors, copies, origin)
                        receipt["birth"]["challenge_birth_number"] = counts["newborns"]
                        # Post hoc Python bookkeeping only. offspring() drops the mark on
                        # the first value change or removal, even if +1 returns later.
                        copies[1].retained = frozenset({EDGE})
                    if uid == CHILD or x in family or y in family:
                        family.add(uid)
                    if CHILD in (x, y):
                        milestone.setdefault("first_offspring", tick+1)
                        counts["direct_offspring"] += 1
                    for h, donor in enumerate(ids):
                        if uid == CHILD:
                            via[uid, h] = h
                        elif donor in via:
                            via[uid, h] = via[donor]
                        if donor == (CHILD, 1) and copies[h].genome.tag.get(EDGE) == donor:
                            milestone.setdefault("first_positive_transfer", tick+1)
                            counts["direct_positive_transfers"] += 1
                last = tick
                event = next(events, None)
                if event is None or event[0] != tick:
                    if len(live) < low:
                        low = len(live)
                        milestone["first_minimum"] = tick+1
                    if len(family) == len(live):
                        milestone.setdefault("all_family", tick+1)
                    if len(via) == 2*len(live):
                        milestone.setdefault("all_strands", tick+1)
                        if all(h == 1 for h in via.values()):
                            milestone.setdefault("all_copy1", tick+1)
            row, ancestors = sample(step, live, family, via, counts)
            timeline.append(row)
            if step % 3600 == 0:
                part = (step-57600)//3600
                v.census(root/f"census{part}", live, part, Counter())
                if part:
                    w = raw[23+part]
                    require(int(w["active"]) == len(live) and int(w["births"]) == window_counts["births"]
                            and int(w["start"])+int(w["ticks"]) == step, "window totals")
                    expected = {(int(r["uid"]), int(r["side"])): int(r["copies"])
                                for r in archived(HERE.parent/"rare/origins.csv")
                                if int(r["field"]) == FIELD and int(r["part"]) == part}
                    require(ancestors == expected, "different strand origins")
                    window_counts.clear()
        require(event is None and not tape.read(1) and "birth" in receipt, "missing or extra events")
    ep, = (r for r in archived(HERE.parent/"birth/episodes.csv") if int(r["field"]) == FIELD)
    require(all(int(ep[k]) == timeline[-1][k] for k in ("births","live","copy0","copy1","continuous"))
            and int(ep["older"]) == timeline[-1]["older_any"], "terminal comparison")
    require(counts["direct_positive_transfers"] and
            {57601, *milestone.values()} == set(extra), "unexpected timeline")
    receipt.update(counts=counts, minimum_live=low, completed=milestone,
                   sha256={k: v.digest(root/k) for k in ("prefix","early","events","offspring","source",
                           "census0","census1","census2","census3","census4","windows")})
    (output/"challenge.csv").write_text(challenge)
    with (output/"timeline.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=timeline[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(timeline)
    (output/"receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    return timeline[-1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    storage = cli.add_mutually_exclusive_group()
    storage.add_argument("--out", type=Path, help="retain the full recording in this new directory")
    storage.add_argument("--check", type=Path, help="read an existing recording without simulating")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work, patch.object(t, "SEED", v.SEED):
        root = args.out.resolve() if args.out else Path(work)/"raw"
        if args.check:
            root = args.check.resolve()
        else:
            generate(root)
        output = Path(work) if args.check else root
        row = audit(root, output)
        for name in ("challenge.csv", "timeline.csv", "receipt.json"):
            require((output/name).read_bytes() == (HERE/name).read_bytes(), "changed "+name)
        print(f"Verified {row['births']:,} challenge births and {row['live']} survivors.")
        print(f"{row['continuous']} of {2*row['live']} memory strands retain the sign from {CHILD}.1.")


if __name__ == "__main__":
    main()
