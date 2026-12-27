"""Reconstruct complete post-entry pedigrees for the two historical dose exceptions."""
import argparse
import csv
from functools import reduce
from operator import xor
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance import followup, screen as s
from examples.research.duet.experience.filters.inheritance.check import verify as v
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.origin_link import trace as t
from examples.research.duet.experience.origin_link.trace import require

CASES = ((4216032844, "I64"), (4216043781, "n64"))


def customize(cu, level, opening, alt):
    v.setup.customize(cu, level, opening, alt)
    p = opening.parent/"filters/inheritance/check/observe.cpp"
    text = v.build.replace(p, p.read_text(), '    record(*z, "source");', '''    record(*z, "source");
    unsigned field;
    if (!(std::cin >> field)) return 5;
    const Habitat treatment(field, interleaved, 2, limit, 60);''')
    p.write_text(v.build.replace(p, text, 'tape, env, "hard"', 'tape, treatment, "hard"'))


def generate(root, jobs):
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = v.build.build(Path(work), "alt", v.HERE/"observe.cpp", customize=customize)

        def one(case):
            field, mode = case
            path = root/mode
            path.mkdir()
            rows = followup.plan(field)[mode]
            lines = [str(field)] + [" ".join(map(str, r[:-1])) for r in rows]
            with (path/"windows").open("x") as out, (path/"lengths").open("x") as err:
                subprocess.run([exe], input="\n".join(lines)+"\n", text=True, check=True,
                               cwd=path, stdout=out, stderr=err)
        list(pool.map(one, CASES))


def motifs(strands):
    g = t.express([x.genome for x in strands])
    units = a.unroll(g, max(x.genome.n for x in strands), ())
    def match(i, goal):
        return bool(len(units) > i and units[i].gain and units[i].oriented == goal)
    older = match(3, a.OLDER)
    rise = match(2, a.RISE)
    return dict(older_any=any(u.gain and u.oriented == a.OLDER for u in units),
                older_row3=older, rise_row2=rise, both=older and rise,
                certified=older and rise and max(units[i].upstream for i in (2, 3)) <= 1)


def entry(root, field, mode):
    require(v.digest(root/"prefix") == v.PREFIX and v.digest(root/"source") == v.ENTRY, "source identity")
    raw = (root/"source").read_bytes()
    people = list(s.population(raw))
    ids = [u for u, pair, age, hist, kind in people if kind == "joint"]
    selection = sorted(ids, key=lambda u: (sha256(f"{field}:{u}".encode()).digest(), u))[:64]
    live = {}
    for uid, pair, age, hist, kind in people:
        copies = []
        for side, (n, values) in enumerate(pair):
            material = dict(zip(t.layout(n), values, strict=True))
            changes = set()
            if uid in selection:
                for k, x in material.items():
                    if k in v.INTERVAL and x:
                        material[k] = 0
                        changes.add(k)
                    if mode == "n64" and k in v.REVERSE and x:
                        material[k] = -x
                        changes.add(k)
            genome = t.Material(n, material, {k: (uid, side) for k, x in material.items() if x})
            copies.append(v.Strand(genome, (uid, side), 0, frozenset(changes), frozenset(changes)))
        require(any(c.original for c in copies) == (uid in selection), "different effective recipients")
        live[uid] = (57600-age, copies)
    return live, set(selection)


def audit(path, field, mode):
    panel = HERE.parent/"dose"
    trial = [str(field), mode]
    past = v.rows(panel/"development.csv")[1:]
    windows = [row[2:] for row in v.rows(panel/"windows.csv") if row[:2] == trial]
    require(len(past) == 24 and len(windows) == 4 and
            [[v.PREFIX, *r] for r in v.rows(path/"windows")] == past+windows, "different history")
    traces = [r for r in v.rows(panel/"traces.csv") if r[:2] == trial]
    require(len(traces) == 5, "incomplete traces")
    live, recipients = entry(path, field, mode)
    starts = {u: copies for u, (_, copies) in live.items()}
    codes = {u: 1 << j for j, u in enumerate(sorted(starts))}
    family = codes.copy()
    selected = sum(codes[u] for u in recipients)
    initial = {u for u, pair in starts.items() if motifs(pair)["both"]}
    old_mask = sum(codes[u] for u in initial)
    # A continuous chain here requires at least one parent expressing both
    # comparisons in every generation. It is not a physical copy path.
    continuous = {u: codes[u] & old_mask for u in starts}
    last = {}
    latest_uid = {}
    totals = Counter()
    observations = []
    edge = ("edge", 3, 0)
    gains = {}
    via_child = set()
    special = (171459, 1)
    first = {}
    events = iter(t.EVENT.iter_unpack((path/"events").read_bytes()))
    event = next(events, None)
    previous = 57599
    with (path/"offspring").open("rb") as tape, patch.object(t, "SEED", v.SEED):
        for part in range(5):
            c = Counter()
            while event and event[0] < 57600 + 3600*part:
                tick, _, uid, x, y, kind, _, _, _ = event
                require(57600 <= tick and previous <= tick, "timing")
                if kind == 1:
                    born, pair = live.pop(uid)
                    bits = family.pop(uid)
                    continuous.pop(uid)
                    present = dict(genealogy=bool(bits & selected),
                                   recipient_strand=any(q.start[0] in recipients for q in pair),
                                   edited_strand=any(q.original for q in pair),
                                   retained_site=any(q.retained for q in pair))
                    for key, alive in present.items():
                        if alive:
                            last[key], latest_uid[key] = tick, uid
                    c["deaths"] += 1
                else:
                    require(kind == 2, "invalid type")
                    v.offspring(tape, tick, uid, (x, y), live, c)
                    donor_word = reduce(xor, t.draws(t.key(tick), 0x71cf02, uid))
                    donors = [live[parent][1][(donor_word >> h) & 1] for h, parent in enumerate((x,y))]
                    if uid == special[0]:
                        require(tick == 57600 and (x, y) == (170573,170807) and donor_word & 3 == 1
                                and not {x, y} & recipients, "unexpected pivotal birth")
                        def describe(pair):
                            g = t.express([q.genome for q in pair])
                            units = a.unroll(g, max(q.genome.n for q in pair), ())
                            return dict(taps=[list(u.taps) for u in units],
                                        gains=[u.gain for u in units],
                                        strands=[sha256(bytes(i+3 for i in q.wire()[1])).hexdigest()
                                                 for q in pair])
                        first = dict(before=describe(donors), after=describe(live[uid][1]),
                                     entry_copies=[list(q.start) for q in donors])
                    for h, q in enumerate(live[uid][1]):
                        source = (x,y)[h], (donor_word >> h) & 1
                        if source in via_child or (uid,h) == special:
                            via_child.add((uid,h))
                        donor = donors[h]
                        if q.genome.tag.get(edge) == (uid, h):
                            gains[uid, h] = dict(tick=tick+1, child=uid, side=h, parents=[x,y],
                                donor_side=(donor_word >> h) & 1, entry=list(q.start),
                                before=donor.genome.values.get(edge), after=q.genome.values[edge],
                                before_pair=motifs(donors), after_pair=motifs(live[uid][1]),
                                other_differences=[t.label(loc) for b in (0,1) for loc in
                                    t.layout(max(donors[b].genome.n,live[uid][1][b].genome.n))
                                    if (b,loc)!=(h,edge) and donors[b].genome.values.get(loc) !=
                                    live[uid][1][b].genome.values.get(loc)])
                    family[uid] = family[x] | family[y]
                    c["births_related"] += bool(family[uid] & selected)
                    via = continuous[x] | continuous[y]
                    continuous[uid] = via if via and motifs(live[uid][1])["both"] else 0
                previous = tick
                event = next(events, None)
            v.census(path/f"census{part}", live, part, c)
            labels = "live marked linked complete pattern overlap longest origins sites newborns passed lost restored".split()
            require(traces[part][2:] == list(map(str, [part, *(c[k] for k in labels)])), "trace mismatch")
            totals.update({k: c[k] for k in ("newborns","deaths","births_related","bases","passed","lost")})
            pops = Counter()
            for u, (_, pair) in live.items():
                pops.update(motifs(pair))
                pops["genealogy"] += bool(family[u] & selected)
                pops["recipient_strands"] += sum(q.start[0] in recipients for q in pair)
                pops["edited_strands"] += sum(bool(q.original) for q in pair)
                pops["continuous_from_entry"] += bool(continuous[u])
            observations.append(dict(tick=57600+3600*part, live=len(live), **pops))
        require(event is None and not tape.read(1), "trailing birth evidence")
    counts = Counter()
    active = Counter()
    retained_tags = Counter()
    dual = Counter()
    ancestry_edge = Counter()
    for u, (_, pair) in live.items():
        require(not family[u] & selected, "recipient ancestry persists")
        for q in pair:
            require(not q.original and q.start[0] not in recipients, "recipient strand persists")
            counts[q.start] += 1
            if q.genome.values.get(edge, 0)>0:
                retained_tags[q.genome.tag[edge]] += 1
        if motifs(pair)["both"]:
            active[tuple(sorted(q.start for q in pair))] += 1
            tags = {q.genome.tag[edge] for q in pair if q.genome.values.get(edge, 0)>0}
            dual.update(tags)
            ancestry_edge["any_positive"] += bool(tags)
            ancestry_edge["positive_net"] += sum(q.genome.values.get(edge,0) for q in pair)>0
    entry_ids = {u: sum(bool(b & bit) for b in family.values()) for u, bit in codes.items()}
    roots = [{"agent":u, "side":h, "copies":n, "entry_agent_both":u in initial,
              "final_genealogical_descendants":entry_ids[u]}
             for (u,h), n in counts.most_common()]
    expression = []
    for ((x, h), (y, i)), n in active.most_common():
        expression.append(dict(left=f"{x}.{h}", right=f"{y}.{i}", terminal_both=n,
                               ancestral_copies_already_sufficient=motifs([starts[x][h], starts[y][i]])["both"]))
    origins = [dict(**gains.get(tag, dict(entry=list(tag))), copies=num, carriers_both=dual[tag])
               for tag,num in retained_tags.most_common()]
    require(not gains[special]["other_differences"] and first["before"]["taps"][3] == [0,-2,1]
            and first["after"]["taps"][3] == [0,-1,1], "different mutation")
    with (HERE.parent/"detour/censuses.csv").open(newline="") as src:
        checkpoints = [r for r in csv.DictReader(src) if [r["field"],r["mode"]] == trial
                       and r["field"] == r["next"] and r["arm"] == "0"]
    for part, (obs, row) in enumerate(zip(observations[1:], checkpoints, strict=True),1):
        require(row["sha256"] == v.digest(path/f"census{part}") and int(row["part"]) == part
                and obs["older_any"] == int(row["older"]) and obs["genealogy"] == int(row["genealogy"])
                and obs["recipient_strands"] == int(row["copies"])
                and obs["edited_strands"] == int(row["changed"]), "detour snapshot")
        for label, recorded in (("genealogy","last_family"), ("recipient_strand","last_copy"),
                                ("edited_strand","last_changed")):
            require(last[label]+1 == int(row[recorded]), "detour family disappearance")
    return dict(field=field, mode=mode, **totals, last_alive=last, last_agent=latest_uid,
                pivotal_birth=first,
                terminal_via_child=sum((uid,h) in via_child for uid in live for h in (0,1)),
                edge_origins=origins, edge_in_final_pair=ancestry_edge,
                entry_with_both=sorted(initial), terminal_entry_ancestors={u:n for u,n in entry_ids.items() if n},
                sequence_roots=roots, terminal_combinations=expression, censuses=observations,
                hashes={p.name:v.digest(p) for p in sorted(path.iterdir()) if p.is_file()})


def results(root, jobs):
    # Separate interpreters keep the seed used by the trace library local.
    with ProcessPoolExecutor(jobs) as pool:
        tasks = [pool.submit(audit,root/m,k,m) for k,m in CASES]
        records = [task.result() for task in tasks]
    require(records[0]["pivotal_birth"] == records[1]["pivotal_birth"], "different birth material")
    return json.dumps(records,indent=2)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--out", type=Path, help="retain the two replayed histories in a new directory")
    source.add_argument("--check", type=Path, help="analyze a retained recording without another replay")
    cli.add_argument("--jobs", choices=(1,2), type=int, default=1)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root = args.check or args.out or Path(work)/"raw"
        if not args.check:
            generate(root, args.jobs)
        require(results(root,args.jobs) == (HERE/"receipt.json").read_text(), "different analysis")
    print("Both dose pedigrees and every child strand verified")
