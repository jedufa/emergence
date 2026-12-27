"""Reconstruct the only unedited varied-stream success and one specified reversion."""
import argparse
from collections import Counter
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
from examples.research.duet.experience.filters.inheritance import records, streams, screen
from examples.research.duet.experience.filters.inheritance.history import replay as h
from examples.research.duet.experience.origin_link import trace as t
from examples.research.duet.experience.origin_link.trace import require

v, a = h.v, h.v.a
FIELD = 3940316921
MASK = 853
DRAWS = t.draws


def custom(cu, level, opening, alt):
    streams.custom(cu, level, opening, alt)
    p = opening.parent/"filters/inheritance/check/observe.cpp"
    code = p.read_text()
    p.write_text(code[:code.index("int main()")])


def simulate(exe, root, command="0"):
    root.mkdir(parents=True)
    with (root/"windows").open("x") as out, (root/"lengths").open("x") as err:
        subprocess.run([exe], cwd=root, input=command+"\n", text=True, stdout=out, stderr=err, check=True)


def draws(key, domain, *args):
    if domain == 0x71cf03:
        key = key[0]^MASK, key[1]
    return DRAWS(key, domain, *args)


def reference():
    rows = [r for i in range(4) for r in records.read(HERE.parent/f"streams/episodes_{i}.csv")
            if r["arm"] == "varied"]
    require([(int(r["field"]), int(r["mask"])) for r in rows] == list(streams.MASK.items())
            and streams.MASK[FIELD] == MASK, "different panel")
    winner, = [r for r in rows if int(r["live"])]
    require(int(winner["field"]) == FIELD, "different winner")
    return winner


def windows(root, output):
    rows = [[v.PREFIX, *r] for r in v.rows(root/"windows")]
    require(len(rows) == 28 and [v.follow.HEADER, *rows[:24]] == v.rows(h.DATA/"development.csv")
            and v.digest(root/"prefix") == v.PREFIX and v.digest(root/"source") == v.ENTRY,
            "source mismatch")
    records.long_analysis.validate(v.SEED, "S2400", rows, solo=True)
    raw = [dict(zip(v.follow.HEADER, r, strict=True)) for r in rows]
    block = "".join(",".join(r)+"\n" for r in rows[24:])
    (output/(root.name+".csv")).write_text(",".join(v.follow.HEADER)+"\n"+block)
    summary = {k: sum(int(r[k]) for r in raw[24:]) for k in
               ("decisions","births","altered","point_changes","up_attempts","down_attempts")}
    summary.update(live=int(raw[-1]["active"]), end_tick=int(raw[-1]["start"])+int(raw[-1]["ticks"]),
                   windows=sha256(block.encode()).hexdigest(), sha256=v.digest(root/"census4"))
    return raw, summary


def units(pair):
    return a.unroll(screen.expressed(pair), max(n for n, _ in pair), ())


def describe(pair):
    return [dict(taps=u.taps, gain=u.gain) for u in units(pair)]


def ancestral_changes(terminal, parent, wire):
    # Work backward from every terminal site. The first difference is the
    # last point change on that path. Stop at creation by growth, even for zero.
    tally = Counter()
    for agent in terminal:
        for copy in (0, 1):
            u, h0 = agent, copy
            search = set(range(len(wire[u][h0][1])))
            while u in parent and search:
                p, d = parent[u][h0]
                now, old = wire[u][h0][1], wire[p][d][1]
                for k in tuple(search):
                    if k >= len(old):
                        search.remove(k)
                    elif now[k] != old[k]:
                        tally[u, h0, k] += 1
                        search.remove(k)
                u, h0 = p, d
    return tally


def restored(wire, u, side, index, inherited):
    pair = list(wire[u])
    n, values = pair[side]
    pair[side] = n, (*values[:index], inherited, *values[index+1:])
    return pair


TARGETS = {a.RISE:"A-B", a.OLDER:"C-B", a.GAP:"C-A", a.CURVE:"A-2B+C"}


def rank(terminal, parent, wire, born):
    ranked = []
    for (u, side, k), count in ancestral_changes(terminal, parent, wire).items():
        p, d = parent[u][side]
        old = wire[p][d][1][k]
        new = wire[u][side][1][k]
        require(abs(new-old) == 1, "point change")
        before = units(restored(wire, u, side, k, old))
        after = units(wire[u])
        added, changes = [], []
        for i, (x, y) in enumerate(zip(before, after, strict=True)):
            if (x.gain or y.gain) and (x.gain, x.taps) != (y.gain, y.taps):
                changes.append(str(i))
                if y.gain and y.oriented in TARGETS and (not x.gain or x.oriented != y.oriented):
                    added.append(f"{i}={TARGETS[y.oriented]}")
        ranked.append(dict(priority=1 if added else 2 if changes else 3, copies=count, step=born[u],
                           child=u, side=side, index=k, site=t.label(screen.PHYSICAL[k]),
                           old=old, new=new, changed_rows=" ".join(changes), added=" ".join(added)))
    return sorted(ranked, key=lambda x: (x["priority"], -x["copies"], x["step"],
                                         x["child"], x["side"], x["index"]))


def reconstruct(root, raw, receipt, undo=None):
    live, founder = h.initialize(root, raw, receipt)
    v.census(root/"source", live, 0, Counter())
    wire = {u: [q.wire() for q in pair] for u, (_, pair) in live.items()}
    parent, born, offsets, saved = {}, {}, {}, {}
    counts = Counter()
    events = iter(t.EVENT.iter_unpack((root/"events").read_bytes()))
    event = next(events, None)
    last = 57600
    low = len(live)
    # Development was unmasked. Patch only the point domain from this boundary.
    with (root/"offspring").open("rb") as tape, patch.object(t, "draws", draws):
        for step in (57600, 57601, *range(57900, 72001, 300)):
            while event and event[0] < step:
                tick, _, uid, x, y, kind, _, _, _ = event
                require(last <= tick, "event order")
                if kind == 1:
                    live.pop(uid)
                else:
                    require(kind == 2 and uid not in wire, "birth identity")
                    v.offspring(tape, tick, uid, (x, y), live, counts)
                    offsets[uid] = tape.tell()
                    bits = reduce(xor, DRAWS(t.key(tick), 0x71cf02, uid))
                    born[uid] = tick+1
                    parent[uid] = [(x, bits & 1), (y, (bits >> 1) & 1)]
                    if undo and uid == undo["child"]:
                        side = undo["side"]
                        p, d = parent[uid][side]
                        donor = live[p][1][d].genome
                        gene = live[uid][1][side].genome
                        loc = screen.PHYSICAL[undo["index"]]
                        require(gene.values[loc] == undo["new"] and donor.values[loc] == undo["old"],
                                "reversion input")
                        gene.values[loc] = donor.values[loc]
                        if donor.values[loc]:
                            gene.tag[loc] = donor.tag[loc]
                        else:
                            gene.tag.pop(loc, None)
                    wire[uid] = [q.wire() for q in live[uid][1]]
                last = tick
                event = next(events, None)
                if (event is None or event[0] != tick) and len(live) < low:
                    low = len(live)
                    receipt["minimum"] = dict(step=tick+1, live=low)
            saved[step] = sorted(live)
            if step > 57600 and step % 3600 == 0:
                part = (step-57600)//3600
                frame = root/f"census{part}"
                if live:
                    v.census(frame, live, part, Counter())
                else:
                    a.census(frame.read_bytes(), last+1, 0)
                require(len(live) == int(raw[23+part]["active"]) and
                        len(parent) == sum(int(r["births"]) for r in raw[24:24+part]), "window counts")
        require(event is None and not tape.read(1), "trailing events or births")
    starts = Counter(q.start for _, pair in live.values() for q in pair)
    receipt.update(checked_alleles=counts["bases"], entry=[
        dict(uid=u, side=side, copies=count, founder_side_depth=founder[u, side],
             agent=describe(wire[u]), strand=wire[u][side]) for (u, side), count in starts.most_common()])
    return saved, wire, parent, born, offsets


def instruction(pick, parent, wire):
    child = pick["child"]
    (x, a0), (y, a1) = parent[child]
    args = [child, pick["step"]-1, x, y, a0, a1, pick["side"], pick["index"], pick["old"], pick["new"]]
    for width, alleles in wire[child]:
        args.extend([width, *alleles])
    return " ".join(map(str, args))


def observe(raw, out):
    ref = reference()
    rows, summary = windows(raw/"varied", out)
    records.check_control(ref, summary)
    receipt = dict(field=FIELD, mask=MASK, source_seed=v.SEED, varied=summary)
    with patch.object(t, "SEED", v.SEED):
        saved, wire, parent, born, offsets = reconstruct(raw/"varied", rows, receipt)
    ranked = rank(saved[72000], parent, wire, born)
    eligible = [r for r in ranked if r["priority"] < 3]
    pick = eligible[0] if eligible else None
    return saved, wire, parent, born, offsets, ranked, pick, receipt


def timeline(saved, wire, parent, born, pick, receipt):
    # Reconstruct family membership through either parent and strand paths
    # through the selected donors separately. A physical path survives edits.
    child, side, index = pick["child"], pick["side"], pick["index"]
    original = h.CHILD
    site = screen.INDEX[h.EDGE]
    require(born[original] == 57601 and parent[original] == [(170573,1), (170807,0)]
            and all(wire[u][d][0] == 4 and wire[u][d][1][site] == 0 for u,d in parent[original])
            and all(n == 4 for n,_ in wire[original]), "unexpected original birth")
    draw = [xs[site] for _,xs in wire[original]]
    receipt["first_draw"] = draw
    family = {u: 0 for u in saved[57600]}
    roots = {(u,d):(u,d) for u in family for d in (0,1)}
    old, chosen, exact, positive, first_positive = {}, set(), set(), set(), set()
    for u, donors in parent.items():
        x, y = donors[0][0], donors[1][0]
        family[u] = family[x] | family[y] | int(u==original) | (2*int(u==child))
        for d, key in enumerate(donors):
            q = u, d
            roots[q] = roots[key]
            bases = wire[u][d][1]
            if u == original or key in old:
                old[q] = d if u == original else old[key]
            if (q == (original,1) or key in first_positive) and len(bases)>site and bases[site]>0:
                first_positive.add(q)
            if q == (child,side) or key in chosen:
                chosen.add(q)
                if len(bases)>index:
                    if (q == (child,side) or key in exact) and bases[index] == pick["new"]:
                        exact.add(q)
                    if (q == (child,side) or key in positive) and bases[index]>0:
                        positive.add(q)
    result, checks = [], []
    for step, agents in sorted(saved.items()):
        row = dict(step=step, live=len(agents), first_family=sum(bool(family[u]&1) for u in agents),
                   selected_family=sum(bool(family[u]&2) for u in agents))
        coords = {(u,d) for u in agents for d in (0,1)}
        first = Counter(old.get(q) for q in coords)
        row.update(first_copy0=first[0], first_copy1=first[1],
                   entry_strands=len({roots[q] for q in coords}), physical=len(coords & chosen),
                   positive=len(coords & positive), exact=len(coords & exact))
        obs = Counter()
        for u in agents:
            rows = units(wire[u])
            seen = {v.oriented for v in rows if v.gain}
            both = len(rows)>3 and rows[2].gain and rows[3].gain and (
                rows[2].oriented == a.RISE and rows[3].oriented == a.OLDER)
            carrier = any((u,d) in positive for d in (0,1))
            obs.update(older=a.OLDER in seen, rise=a.RISE in seen, gap=a.GAP in seen, curve=a.CURVE in seen,
                       both=bool(both), positive_agents=carrier, both_positive=bool(both and carrier))
        result.append(dict(**row, **obs))
        if step > 57600 and step % 3600 == 0:
            checks.append([MASK,1,1,*draw,0,2*sum(tick<=step for tick in born.values()),
                           first[None],first[0],first[1],len(coords & first_positive)])
    digest = sha256("".join(",".join(map(str,r))+"\n" for r in checks).encode()).hexdigest()
    ref = reference()
    require(digest == ref["trace"] and result[-1]["exact"] == pick["copies"]
            and all(result[-1][k] == int(ref[k]) for k in ("older","rise","gap","curve")), "trace")
    receipt["trace_sha256"] = digest

    # Post hoc, after the single reversion. Compare the selected strand's
    # entry sequence with both earlier donors, whether similar or different.
    start = roots[child, side]
    strand = wire[start[0]][start[1]]
    distances = []
    for u, d in parent[original]:
        delta = screen.difference([strand], [wire[u][d]])
        distances.append(dict(donor=[u,d], differences=[f"{k}.{x}.{y}" for _,k,x,y in delta]))
    receipt["post_hoc"] = dict(
        donor_distances=distances,
        matching_entry_copies=sum(q == strand for u in saved[57600] for q in wire[u]),
        selected_parent_descends_from_first=[bool(family[u]&1) for u, _ in parent[child]],
        selected_strand_roots=[roots[child,d] for d in (0,1)])
    return result


def selection(wire, parent, born, pick):
    child, side, k = pick["child"], pick["side"], pick["index"]
    unmutated = [wire[p][d] for p,d in parent[child]]
    prior = restored(wire, child, side, k, pick["old"])
    ordered = t.OLD+list(t.layout(unmutated[side][0])[22:])
    block, lane = divmod(ordered.index(screen.PHYSICAL[k]),4)
    with patch.object(t, "SEED", v.SEED):
        word = draws(t.key(born[child]-1), 0x71cf03, child, side, block)[lane]
    require(word%1024 < 8 and pick["new"]-pick["old"] == (1 if word&1024 else -1), "draw")
    path = []
    x, d = child, side
    while x in parent:
        path.append([born[x], x, d])
        x, d = parent[x][d]
    return dict(**pick, donors=parent[child], mutation_word=word,
                entry=[x,d], path_from_entry=path[::-1], inherited=unmutated,
                newborn=wire[child], actual=describe(wire[child]), restored=describe(prior))


def reversion(raw, out, wire, pick, offsets):
    from struct import pack
    base, branch = raw/"varied", raw/"undo"
    rows, summary = windows(branch, out)
    verification = {}
    with patch.object(t, "SEED", v.SEED):
        reconstruct(branch, rows, verification, undo=pick)
    summary["checked_alleles"] = verification["checked_alleles"]
    child, side, k = pick["child"], pick["side"], pick["index"]
    require(v.digest(base/"early") == v.digest(branch/"early"), "different early events")
    n = offsets[child]
    require((branch/"offspring").read_bytes()[:n] == (base/"offspring").read_bytes()[:n],
            "different births before reversion")
    before = (base/"events").read_bytes()
    stop = next(i+1 for i, ev in enumerate(t.EVENT.iter_unpack(before)) if ev[2]==child and ev[5]==2)
    require(before[:t.EVENT.size*stop] == (branch/"events").read_bytes()[:t.EVENT.size*stop],
            "different event prefix")
    expected = restored(wire, child, side, k, pick["old"])
    require((branch/"after").read_bytes() == b"".join(
        pack(f"<i{len(xs)}b", n, *xs) for n,xs in expected), "wrong reversion")
    summary["after_sha256"] = v.digest(branch/"after")
    summary["identical_birth_bytes"] = n
    summary["identical_events"] = stop
    return summary


def finish(raw, out, exe=None):
    saved, wire, parent, born, offsets, ranked, pick, receipt = observe(raw, out)
    receipt["candidate_counts"] = Counter(x["priority"] for x in ranked)
    require(pick is not None, "no eligible changes, no reversion")
    # Include the selected birth and the first minimum alongside regular samples.
    current = set(saved[57600])
    events = iter(t.EVENT.iter_unpack((raw/"varied/events").read_bytes()))
    event = next(events, None)
    for step in sorted({pick["step"], receipt["minimum"]["step"]}):
        while event and event[0]<step:
            (current.remove if event[5] == 1 else current.add)(event[2])
            event = next(events, None)
        saved[step] = sorted(current)
    rows = timeline(saved, wire, parent, born, pick, receipt)
    receipt["selected"] = selection(wire, parent, born, pick)
    record = receipt["selected"]
    record["child_changes"] = screen.difference(record["inherited"], record["newborn"])
    if exe:
        simulate(exe, raw/"undo", instruction(pick, parent, wire))
    receipt["undo"] = reversion(raw, out, wire, pick, offsets)
    receipt["sha256"] = {f"{arm}/{name}": v.digest(raw/arm/name)
                         for arm in ("varied","undo")
                         for name in ("early","prefix","source","events","offspring","windows",
                                      "census1","census2","census3","census4")}
    for name, table in (("timeline.csv", rows), ("ranked.csv", ranked)):
        screen.save(out/name, table)
    (out/"receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="retain recordings in a new directory")
    mode.add_argument("--check", type=Path, help="verify retained recordings without simulating")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        exe = None
        if args.check:
            raw = args.check.resolve()
            out = tmp
        else:
            raw = args.out.resolve() if args.out else tmp/"raw"
            raw.mkdir(parents=True)
            out = raw
            exe = v.build.build(tmp, "alt", HERE/"observe.cpp", customize=custom)
            simulate(exe, raw/"varied")
        result = finish(raw, out, exe)
        for name in ("receipt.json", "timeline.csv", "ranked.csv", "varied.csv", "undo.csv"):
            require((out/name).read_bytes() == (HERE/name).read_bytes(), "changed "+name)
        pick = result["selected"]
        print("Verified", result["varied"]["births"], "varied births.")
        print("Selected", pick["child"], pick["site"], "at", pick["step"])
        print("Reversion ended at", result["undo"]["end_tick"], "with", result["undo"]["live"], "alive.")


if __name__ == "__main__":
    main()
