"""Reconstruct the detached assay in packet order, independent of the primary reader."""

from hashlib import sha256
from itertools import product, zip_longest
import json
from random import Random


def require(ok, label):
    if not ok:
        raise ValueError(label)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def sign(x):
    return (x > 0) - (x < 0)


class Controller:
    """Diploid expression and immutable state transitions with native ties."""

    def __init__(self, left, right, base, gain):
        lengths = [n * (n + 9) for n in range(7)]
        require(len(left) in lengths and len(right) in lengths and len(base) == 7
                and gain == 96 and all(-3 <= x <= 3 for x in left + right), "controller format")
        genes = [a + b for a, b in zip_longest(left, right, fillvalue=0)]
        self.zero = (0,) * lengths.index(len(genes))
        self.base = base
        self.links, self.motors = [], []
        for i, _ in enumerate(self.zero):
            row = genes[lengths[i]:lengths[i + 1]]
            self.links.append((sign(row[0]), *map(sign, row[9::2])))
            self.motors.append([gain * weight for weight in row[2:9]])

    def advance(self, hidden, readings, diagonal=True):
        require(len(hidden) == len(self.zero), "hidden width")
        for value in readings:
            previous = (value, *hidden)
            updated = []
            for weights in self.links:
                # The last weight on each row is its diagonal. All row
                # updates read the same old vector, including self-links.
                stop = len(weights) if diagonal else len(weights) - 1
                total = sum(weights[j] * previous[j] for j in range(stop))
                updated.append(max(-1023, min(1023, total)))
            hidden = tuple(updated)
        return hidden

    def choose(self, hidden):
        scores = list(self.base)
        for state, motors in zip(hidden, self.motors, strict=True):
            for i, effect in enumerate(motors):
                scores[i] += effect * sign(state)
        return max(range(7), key=scores.__getitem__), hidden, scores


def randomizer(family, seed, name):
    key = f"duet-reversal-v1/{family}/{seed}/{name}".encode("ascii")
    return Random(int.from_bytes(sha256(key).digest(), "big"))


def schedule(family, seed):
    """Generate packets, reversals and gap lengths in units of four decisions."""
    order = randomizer(family, seed, "packets")
    mapping = randomizer(family, seed, "map")
    switches = randomizer(family, seed, "changes")
    gaps = randomizer(family, seed, "gaps")
    if family == "level":
        cues = [(v, v) for v in range(24, 73, 16)]
        gather = mapping.sample(cues, 2)
    else:
        require(family == "order", "unknown family")
        cues = list(product((24, 72), repeat=2))
        equal = mapping.randrange(2) == 0
        gather = [pair for pair in cues if (pair[0] == pair[1]) == equal]
    packets = [order.sample(cues, 4) for _ in range(16)]
    flips = [switches.randrange(4, 6), switches.randrange(9, 11)]
    pauses = {p: gaps.randrange(19, 26) for p in (7, 12)}
    return cues, gather, packets, flips, pauses


def stats(actions, feedback, hits, flips):
    windows = [hits[4 * k:4 * k + 16] for k in flips]
    first = [sum(w[:8]) for w in windows]
    last = [sum(w[8:]) for w in windows]
    latency = []
    for window in windows:
        times = [8 + i for i in range(9) if sum(window[i:i + 8]) >= 6]
        latency.append(times[0] if times else None)
    return dict(actions="".join(map(str, actions)),
                feedback="".join({12: "-", 48: ".", 84: "+"}[v] for v in feedback),
                hits=sum(hits), net=sum(1 if hit else -1 for hit in hits),
                misses=len(actions) - actions.count(0) - actions.count(5),
                first=first, last=last, latency=latency, post=list(map(sum, windows)))


def assess(family, seed, net, factual):
    cues, gather, packets, flips, pauses = schedule(family, seed)
    branches, evidence, assignments = {}, {}, []
    noise = randomizer(family, seed, "noise")
    overrides = {"noise": [12 + 72 * noise.randrange(2) for _ in range(64)]}
    for arm in ("informative", "opposite", "steady", "sham", "scrambled", "noise", "reset", "ablated"):
        state = factual
        goal = {c: 5 if ((c in gather) != (arm == "opposite")) else 0 for c in cues}
        history = arm in ("informative", "opposite")
        if history:
            evidence[arm] = []
        actions, feedback, hits = [], [], []
        for p, packet in enumerate(packets):
            if p in flips:
                if arm != "steady":
                    goal = {cue: 5 - value for cue, value in goal.items()}
                if arm == "reset":
                    state = net.zero
            for cue in packet:
                state = net.advance(state, cue, arm != "ablated")
                action = net.choose(state)[0]
                hit = action == goal[cue]
                value = 84 if hit else 12 if action in (0, 5) else 48
                if arm in overrides:
                    value = overrides[arm][len(actions)]
                actions.append(action)
                feedback.append(value)
                hits.append(hit)
                state = net.advance(state, [value], arm != "ablated")
            if p + 1 in pauses:
                state = net.advance(state, [48] * pauses[p + 1], arm != "ablated")
                if history:
                    evidence[arm].append([net.choose(net.advance(start, cue))
                                          for start in (state, net.zero) for cue in cues])
                if arm == "informative":
                    assignments.append([goal[c] for c in cues])
        if arm == "informative":
            overrides["scrambled"] = feedback.copy()
            randomizer(family, seed, "shuffle").shuffle(overrides["scrambled"])
        branches[arm] = stats(actions, feedback, hits, flips)
    probes = []
    for ordinary, opposite, targets in zip(evidence["informative"], evidence["opposite"],
                                            assignments, strict=True):
        require(ordinary[4:] == opposite[4:], "reset probes")
        a, b = ordinary[:4], opposite[:4]
        both = sum((x[0], y[0]) == (t, 5 - t) for x, y, t in zip(a, b, targets, strict=True))
        changes = [sum(x[k] != y[k] for x, y in zip(a, b, strict=True)) for k in range(3)]
        probes.append(dict(both_correct=both, switches=changes[0], hidden=changes[1], scores=changes[2],
                           actions=["".join(str(v[0]) for v in group) for group in (a, b, ordinary[4:])]))
    plan = dict(seed=seed, family=family, cues=[cues.index(c) for packet in packets for c in packet],
                gather=sorted(cues.index(c) for c in gather), changes=[4 * p for p in flips],
                gaps=list(pauses.values()))
    return dict(branches=branches, probes=probes, probe_sha256=digest(canonical(evidence)),
                screen=qualifies(branches, probes), schedule=plan,
                updates=8 * (64 * 3 + sum(pauses.values())) + 2 * 2 * 2 * 4 * 2)


def accuracy(branch):
    return (len(branch["first"]) == len(branch["last"]) == 2 and
            all(a + b >= 12 and b >= 6 for a, b in zip(branch["first"], branch["last"], strict=True)))


def qualifies(branches, probes):
    return (accuracy(branches["informative"]) and accuracy(branches["opposite"])
            and len(probes) == 2 and all(gap["both_correct"] >= 3 for gap in probes))
