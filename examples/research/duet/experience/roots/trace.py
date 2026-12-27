"""Reconstruct the establishment and two physical chromosome paths of bias origin 330."""
import argparse
from collections import Counter, namedtuple
import csv
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.bias import study  # noqa: E402
from examples.research.duet.experience.crosscheck.test_diploid_oracle import (  # noqa: E402
    MASK, OLD, clip, draws, layout, rotate, sign,
)

SEED = 3310814471
EXPECTED = "5ebbcc0cb8292e062551599dd43b2b4d0c27038bc7d1ef9682b64f88e7ca475b"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def counters(folder, archive=None):
    raw = (folder/"counters.csv").read_bytes()
    check(sha256(raw).hexdigest() == EXPECTED, "original 28-window fingerprint mismatch")
    header, *rows = list(csv.reader(raw.decode().splitlines()))
    check(header == study.HEADER and study.KEYS[330] == SEED, "bias schema or seed mismatch")
    study.validate(SEED, rows, 1)
    if archive:
        with archive.open(newline="") as src:
            reader = csv.reader(src)
            check(next(reader) == header, "archive header mismatch")
            actual = [r for r in reader if r[:2] == [str(SEED), "1"] and r[2] != "short"]
            check(actual == rows, "archive row mismatch")
    return [dict(zip(header, row)) for row in rows]


def numeric(path):
    with path.open(newline="") as src:
        reader = csv.reader(src)
        row = namedtuple("Record", next(reader))
        for r in reader:
            yield row(*map(int, r))


def ancestry(folder, choice, measurements):
    lives = [None, *numeric(folder/"lives.csv")]
    terminals = {r.uid for r in lives[1:] if not r.dead}
    check(len(lives) == int(measurements[-1]["born"])+257
          and len(terminals) == int(measurements[-1]["active"])
          and choice["uid"] in terminals, "terminal census mismatch")
    ancestors, selected = set(terminals), {choice["uid"]}
    # A retained row is an unbroken *address*, irrespective of subsequent edits.
    widths = [[0, 0] for _ in lives]
    for uid in terminals:
        widths[uid] = [lives[uid].w0, lives[uid].w1]
    for uid in range(len(lives)-1, 0, -1):
        r = lives[uid]
        check(uid == r.uid and bool(r.ancestor) == (uid in ancestors)
              and bool(r.selected) == (uid in selected)
              and widths[uid] == [r.retained0, r.retained1], "ancestry mismatch")
        if uid <= 256:
            check(not (r.born or r.w0 or r.w1), "nonempty founder")
            continue
        pa, pb = lives[r.a], lives[r.b]
        check(pa.negative != pb.negative and r.generation == max(pa.generation, pb.generation)+1
              and r.balance == 30, "birth mismatch")
        for group in (ancestors, selected):
            if uid in group:
                group.update((r.a, r.b))
        for side, (p, donor) in enumerate(((pa, r.donor0), (pb, r.donor1))):
            check(p.born < r.born < (p.dead or 72001), "parent identity mismatch")
            old = (p.w0, p.w1)[donor]
            widths[p.uid][donor] = max(widths[p.uid][donor], min(widths[uid][side], old))
    return lives


def tick_key(tick):
    a = SEED ^ rotate(1, 13) ^ rotate(tick, 3) ^ 0x9e3779b9 ^ 3
    b = rotate(SEED, 11) ^ rotate(1, 19) ^ rotate(tick, 9) ^ 0xbb67ae85
    a = (a+rotate(b, 15)) & MASK
    b ^= rotate(a, 21)
    return (a+rotate(b, 9)) & MASK, b


def inherit(old, tick, child, side, n):
    """Independent point and blank-resize replay for a whole copy, including n=0."""
    key = tick_key(tick)
    donor = (reduce(xor, draws(key, 0x71cf02, child)) >> side) & 1
    genes = dict(zip(layout(n), old, strict=True))
    tape = OLD+list(layout(n)[22:]) if n else []
    edits = []
    for off in range(0, len(tape), 4):
        for label, x in zip(tape[off:off+4], draws(key, 0x71cf03, child, side, off//4)):
            if x % 1024 < 8 and label in genes:
                before = genes[label]
                genes[label] = clip(before+(1 if x & 1024 else -1), 3)
                if genes[label] != before:
                    edits.append(f"{layout(n).index(label)}:{before}>{genes[label]}")
    roll = draws(key, 0x71d101, child, side)[0] % 1024
    width = max(0, min(6, n + int(roll < 24) - int(24 <= roll < 48)))
    return donor, [genes.get(label, 0) for label in layout(width)], " ".join(edits)


def circuit(a, b):
    def decode(values):
        n = next(i for i in range(7) if len(values) == len(layout(i)))
        return n, dict(zip(layout(n), values))
    (n, x), (m, y) = decode(a), decode(b)

    def g(*label):
        return x.get(label, 0)+y.get(label, 0)
    return [dict(sense=sign(g("input", i)), edges=[sign(g("edge", i, j)) for j in range(i)],
                 motor=[g("motor", i, k) for k in range(7)]) for i in range(max(n, m))]


def comparator(net):
    # Sufficient wiring at these exact indices. Other implementations may exist.
    if len(net) < 5:
        return False
    zero = net[0]["sense"] == 0
    return (net[1]["sense"] == net[4]["sense"] == 1
            and (zero or net[1]["edges"][0] == net[4]["edges"][0] == 0)
            and net[4]["edges"][1:] == [-1, 0, 0]
            and net[4]["motor"][5] > net[4]["motor"][0])


def paths(folder, lives, uid):
    with (folder/"copies.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    evidence, active, tagged = [], set(), set()
    for side in (0, 1):
        prefix = 6
        expected = uid, side
        path = []
        for r in rows:
            if int(r["side"]) != side:
                continue
            j, a = int(r["uid"]), int(r["copy"])
            check((j, a) == expected, "broken copy path")
            x = lives[j]
            n = (x.w0, x.w1)[a]
            prefix = min(n, prefix)
            bases, other = (list(map(int, r[k].split())) for k in ("loci", "other_loci"))
            check(len(bases) == len(layout(n)) and
                  len(other) == len(layout((x.w1, x.w0)[a])), "physical width mismatch")
            net = circuit(bases, other)
            if j == uid:
                terminal = net
            if prefix:
                active.add(j)
            if prefix >= 5 and comparator(net):
                tagged.add(j)
            path.append((x, a, n, prefix, bases, comparator(net)))
            expected = (x.a, x.b)[a], (x.donor0, x.donor1)[a]
        check(expected == (0, -1), "no founder")
        path.reverse()
        for i, (x, a, n, prefix, bases, delta) in enumerate(path):
            edits = ""
            if i:
                old, donor, old_n, _, genes, _ = path[i-1]
                picked, actual, edits = inherit(genes, x.born-1, x.uid, a, old_n)
                check((picked, actual) == (donor, bases), "gene replay mismatch")
            evidence.append(dict(side=side, step=i, uid=x.uid, born=x.born, copy=a, width=n,
                                 retained=prefix, depth=x.depth, comparator=int(delta), edits=edits))
    with (folder/"transmissions.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=evidence[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(evidence)
    return evidence, active, tagged, terminal


def compute(net, xs):
    h = [0]*len(net)
    for x in xs:
        h = [clip(u["sense"]*x+sum(a*b for a, b in zip(u["edges"], h)), 1023) for u in net]
    bonus = [96*sum(sign(v)*u["motor"][k] for v, u in zip(h, net)) for k in range(7)]
    return h, bonus


def score(net, choice):
    readings = choice["balances"]
    check(readings[-2]+choice["previous_intake"]-1 == readings[-1]
          and readings[-1]+choice["intake"]-1 == choice["ending"], "wrong balance")
    result = {}
    for branch in ("actual", "changed"):
        xs = readings.copy()
        if branch == "changed":
            xs[-2] = readings[-1]+1+choice["previous_intake"]
        h, bonus = compute(net, xs)
        totals = [b+c for b, c in zip(choice["base"], bonus)]
        winner = totals.index(max(totals))
        check(totals.count(max(totals)) == 1 and (winner == 5) == (branch == "actual")
              and choice[branch] == dict(action=winner, h=h, bonus=bonus), "decision mismatch")
        result[branch] = totals
    return result


def edge_check(folder):
    """Test the three selected carriers, rebuilding states after a private edit."""
    ids = (155667, 155812, 213309)
    genes = {}
    with (folder/"copies.csv").open(newline="") as src:
        for x in csv.DictReader(src):
            uid = int(x["uid"])
            if uid in ids:
                pair = [list(map(int, x[k].split())) for k in ("loci", "other_loci")]
                if x["copy"] == "1":
                    pair.reverse()
                check(genes.setdefault(uid, pair) == pair, "inconsistent diploid genes")
    records = {}
    with (folder/"link.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            uid, t, mode, side, old = map(int, (row[k] for k in
                                                ("uid", "end", "mode", "sign", "previous_intake")))
            values = [list(map(int, row[k].split())) for k in ("readings", "base", "hidden", "bonus")]
            xs, base, hidden, bonus = values
            check(xs[-2] == xs[-1]+1-side*abs(old), "sign substitution mismatch")
            pair = [s.copy() for s in genes[uid]]
            if mode == 1:
                for s in pair:
                    if len(s) > 63:
                        s[63] = 0
            check(compute(circuit(*pair), xs) == (hidden, bonus), "link replay mismatch")
            scores = [b+c for b, c in zip(base, bonus)]
            action = int(row["action"])
            check(scores[action] == max(scores), "not a winning action")
            context = records.setdefault((uid, t), {})
            check((mode, side) not in context, "duplicate rescore")
            context[mode, side] = (action, xs, base, scores)
    stats = {uid:dict(contexts=0, intact=0, removed=0, restored=0) for uid in ids}
    for (uid, t), alternatives in records.items():
        check(len(alternatives) == 6, "incomplete edge test")
        counts = stats[uid]
        counts["contexts"] += 1
        for sign_value in (1, -1):
            original = alternatives[0, sign_value]
            check(original == alternatives[2, sign_value]
                  and original[1:3] == alternatives[1, sign_value][1:3], "changed replay context")
        for mode, name in enumerate(("intact", "removed", "restored")):
            gain, loss = alternatives[mode, 1], alternatives[mode, -1]
            check(gain[1][:-2] == loss[1][:-2] and gain[1][-1] == loss[1][-1]
                  and gain[2] == loss[2], "unmatched gain and loss")
            if (gain[0] == 5) != (loss[0] == 5):
                check((gain[0], loss[0]) == (5, 0), "unexpected switch direction")
                counts[name] += 1
                counts.setdefault("first_switch", t)
    return stats


def survivors(folder, lives):
    """Follow the address, even when its value is changed by a later edit."""
    source = 155667
    carried = bytearray(len(lives))
    carried[source] = 2  # UID 155667, copy 1
    allele = {(source, 1): (-1, True)}
    check(layout(5)[63] == ("edge", 4, 1), "wrong physical address")
    for x in lives[source+1:]:
        for side, (p, donor, n) in enumerate(((x.a, x.donor0, x.w0), (x.b, x.donor1, x.w1))):
            if n >= 5 and carried[p] & (1 << donor):
                carried[x.uid] |= 1 << side
                value, continuous = allele[p, donor]
                # Physical address 63 uses point draw 63 (block 15, lane 3).
                word = draws(tick_key(x.born-1), 0x71cf03, x.uid, side, 15)[3]
                if word % 1024 < 8:
                    value = clip(value+(1 if word & 1024 else -1), 3)
                allele[x.uid, side] = value, continuous and value < 0
    stats = Counter()
    seen = set()
    with (folder/"terminal.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            uid = int(row["uid"])
            check(uid not in seen and not lives[uid].dead, "wrong terminal agent")
            seen.add(uid)
            a, b = [list(map(int, row[key].split())) for key in ("a", "b")]
            net = circuit(a, b)
            tag = carried[uid]
            retained = 0
            for side, strand in enumerate((a, b)):
                if tag & (1 << side):
                    value, continuous = allele[uid, side]
                    check(value == strand[63], "wrong inherited edge")
                    retained += int(continuous)
            stats.update(negative_line_copies=retained, negative_line_agents=int(retained > 0))
            negative = len(net) >= 5 and net[4]["edges"][1] == -1
            stats.update(agents=1, copies=int(bool(tag & 1))+int(bool(tag & 2)), both=int(tag == 3),
                         any=int(bool(tag)), negative=int(negative), comparator=int(comparator(net)),
                         descended_comparator=int(bool(tag) and comparator(net)))
    check(len(seen) == sum(not x.dead for x in lives[1:]), "incomplete census")
    return stats


def founding(folder, lives, uid, birth):
    """Check donor identities, expressed parity and the first child-to-parent budget."""
    genes = {}
    for x in numeric(folder/"native.csv"):
        key = x.uid, x.feature, x.action, x.copy
        if x.parent:
            check((lives[x.uid].a, lives[x.uid].b)[x.copy] == x.parent
                  and genes[x.parent, x.feature, x.action, x.donor] == x.prior
                  and abs(x.value-x.prior) <= 1, "wrong native transmission")
        genes[key] = x.value

    def weight(agent, feature, action):
        return int(sum(genes[agent, feature, action, h] for h in (0, 1))/2)

    ledger = []
    for row in numeric(folder/"early.csv"):
        parity = 16 if (row.end-1) % 2 else -16
        for action, bias, term in ((0, row.rest_bias, row.rest_parity),
                                   (5, row.gather_bias, row.gather_parity)):
            check(bias == weight(row.uid, 0, action) and term == parity*weight(row.uid, 14, action),
                  "wrong native bias or parity")
        if row.uid == uid and row.end <= birth:
            ledger.append(row)
    balance = 30
    for i, x in enumerate(ledger, 1):
        check(x.end == lives[uid].born+i and x.before == balance
              and x.action in (0, 5, 6), "wrong first-parent sequence")
        balance += x.intake-int(x.action != 0)-15*int(x.end == birth)
        check(x.ending == balance, "wrong first-parent energy ledger")
    check(ledger[-1].before >= 60 and ledger[-1].action == 0 and ledger[-1].end == birth,
          "first reproduction mismatch")
    return ledger


def summarize(folder, archive=None):
    measures = counters(folder, archive)
    choice = json.loads((folder/"choice.json").read_text())
    lives = ancestry(folder, choice, measures)
    path, active, tagged, net = paths(folder, lives, choice["uid"])
    firsts, counts = {}, Counter()
    for s in numeric(folder/"switches.csv"):
        favorable = (s.actual == 5) == (s.previous_intake > 0)
        check((s.actual == 5) != (s.alternate == 5) and (s.end-1) % 19 == 7, "invalid switch")
        window = (s.end-1)//2400 if s.end <= 57600 else 24+(s.end-57601)//3600
        counts[window, "favors" if favorable else "avoids"] += 1
        for label, valid in (("any", True), ("retained_path", s.uid in active),
                             ("unit4", s.uid in tagged and sign(s.u4) != sign(s.other_u4)
                              and s.sign_changes == 1)):
            if valid and label not in firsts:
                firsts[label] = s._asdict()
    for i, v in enumerate(measures):
        for name in ("favors", "avoids"):
            check(int(v[name]) == counts[i, name], "switch count mismatch")
    first = next(x for x in lives[257:] if x.generation == 2)
    child = next(i for i in (first.a, first.b) if i > 256)
    ledger = founding(folder, lives, child, first.born)
    info = dict(founders=[r.uid for r in lives[1:257] if r.ancestor],
                generation1=[r.uid for r in lives[257:] if r.generation == 1 and r.ancestor],
                generation2=[r.uid for r in lives[257:] if r.generation == 2 and r.ancestor],
                first_grandchild=first.uid, bridge=child, actions=Counter(s.action for s in ledger),
                intake=sum(s.intake for s in ledger), first_switches=firsts,
                first_retained=next(r.uid for r in lives[257:] if r.retained0+r.retained1),
                paths=[], units=net, scores=score(net, choice), links=edge_check(folder),
                terminal=survivors(folder, lives))
    for side in (0, 1):
        route = [r for r in path if r["side"] == side]
        record = dict(steps=route[-1]["step"], founder=route[0]["uid"])
        for name, key, need in (("first_unit", "width", 1), ("persistent", "retained", 1),
                                ("fifth_row", "retained", 5)):
            record[name] = next((r["uid"] for r in route if r[key] >= need), None)
        record["comparator"] = next((r["uid"] for r in route if r["uid"] in tagged
                                     and r["retained"] >= 5), None)
        info["paths"].append(record)
    (folder/"summary.json").write_text(json.dumps(info, indent=2)+"\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the genealogy and decision records")
    parser.add_argument("--archive", type=Path, help="optionally compare against bias.csv directly")
    parser.add_argument("--check", action="store_true", help="repeat analysis of existing trace files")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.check:
        out.mkdir(parents=True)
        with tempfile.TemporaryDirectory(dir=out) as work:
            exe = Path(work)/"record"
            subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3", "-DDUET_UNITS=2",
                            HERE/"record.cpp", "-o", exe], check=True)
            data = subprocess.check_output([exe], cwd=out)
        (out/"counters.csv").write_bytes((",".join(study.HEADER)+"\n").encode()+data)
    info = summarize(out, args.archive)
    print("All 28 windows match the intact trajectory.")
    print("Founders of terminal agents", info["founders"])
    print("First nonfounder parent", info["bridge"])
    print("Selected agent scores", info["scores"])
    print("Rest vs gather switches with the negative link intact, removed and restored")
    for uid, result in info["links"].items():
        print(uid, *(result[k] for k in ("intact", "removed", "restored")), "/", result["contexts"])
    print("Wrote evidence to", out)


if __name__ == "__main__":
    main()
