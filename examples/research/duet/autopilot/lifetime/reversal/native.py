"""Independent dense oracle, relaxed sign bounds and native scalar replay."""

from itertools import product
from pathlib import Path
import subprocess
import tempfile

from . import protocol as task
from .census import BUILDS, HERE, check, digest, p, save, stamp


def sign(x):
    return int(x > 0) - int(x < 0)


def winner(scores):
    return scores.index(max(scores))


class Model:
    def __init__(self, cap):
        self.uid = int(cap["agent"])
        self.strands, self.n, _, _, self.base, self.gain = p.decode(cap)
        self.initial = tuple(map(int, cap["factual_hidden"].split()))

        def gene(k):
            return sum(s[k] for s in self.strands if k < len(s))

        offsets = p.OFFSETS[:self.n]
        self.sense = tuple(sign(gene(k)) for k in offsets)
        self.links = tuple(tuple(sign(gene(k + 9 + 2 * j)) for j in range(i + 1))
                           for i, k in enumerate(offsets))
        self.motor = tuple(tuple(self.gain * gene(k + 2 + a) for k in offsets) for a in range(7))
        self.lookup = {}
        check(winner(self.score(self.initial)) == int(cap["actual"]), "factual motor drift")

    def step(self, before, x, ablated):
        out = []
        for v, links in zip(self.sense, self.links, strict=True):
            terms = links[:-1] if ablated else links
            value = v * x + sum(w * before[j] for j, w in enumerate(terms))
            out.append(max(-1023, min(1023, value)))
        return tuple(out)

    def score(self, state):
        signs = tuple(map(sign, state))
        if signs not in self.lookup:
            self.lookup[signs] = tuple(base + sum(x * w for x, w in zip(signs, motors, strict=True))
                                       for base, motors in zip(self.base, self.motor, strict=True))
        return self.lookup[signs]

    def ceiling(self):
        # Acyclic, lower-triangular paths wash out in <= n common steps.
        # Only a driven self-link or its descendants can retain differences.
        driven, persistent = [], []
        for i, links in enumerate(self.links):
            parents = [j for j, w in enumerate(links[:-1]) if w]
            driven.append(bool(self.sense[i] or any(driven[j] for j in parents)))
            persistent.append(bool((driven[i] and links[-1]) or any(persistent[j] for j in parents)))
        check(all(flag or v == 0 for flag, v in zip(driven, self.initial, strict=True)), "unreachable state")
        groups = {}
        for signs in product(*[(-1, 0, 1) if flag else (0,) for flag in driven]):
            key = tuple(v for v, flag in zip(signs, persistent, strict=True) if not flag)
            groups.setdefault(key, set()).add(winner(self.score(signs)))
        winners = set().union(*groups.values())
        return dict(driven=sum(driven), persistent=sum(persistent), possible=sorted(winners),
                    variable=len(winners) > 1, both=set(task.TASK) <= winners,
                    gap_variable=any(len(g) > 1 for g in groups.values()),
                    gap_both=any(set(task.TASK) <= g for g in groups.values()))


class Actor:
    """Track all updates, including single-cue forks and zero-width copies."""

    def __init__(self, model, ablated, segments, initial=None):
        self.model, self.ablated, self.segments = model, ablated, segments
        self.uid = model.uid
        self.state = model.initial if initial is None else initial
        self.rows = []
        segments.append((self.state, ablated, self.rows))

    def fork(self, clear):
        return Actor(self.model, self.ablated, self.segments, (0,) * self.model.n if clear else self.state)

    def hidden(self):
        return self.state

    def scores(self):
        return self.model.score(self.state)

    def receive(self, x):
        self.state = self.model.step(self.state, x, self.ablated)
        scores = self.scores()
        self.rows.append((x, *self.state, *scores, winner(scores)))

    def present(self, cue):
        for x in cue:
            self.receive(x)
        return self.rows[-1][-1]


def encode(model, segments):
    inputs, expected = [], []
    widths = [p.OFFSETS.index(len(s)) for s in model.strands]
    for initial, ablated, rows in segments:
        check(1 <= len(rows) <= 242, "empty or overlong segment")
        data = (*widths, model.gain, int(not ablated), len(rows), *model.strands[0], *model.strands[1],
                *initial, *model.base, *(r[0] for r in rows))
        inputs.append(" ".join(map(str, data)))
        expected.extend(",".join(map(str, row)) for row in rows)
    return ("\n".join(inputs) + "\n").encode(), ("\n".join(expected) + "\n").encode()


def assess(plan, cap):
    model = Model(cap)
    bounds = model.ceiling()
    segments = []
    result = task.evaluate(plan, model.uid, lambda ablated: Actor(model, ablated, segments))
    # Every active segment and every fork has a native duplicate. No extra
    # updates on the parent between frozen probes. Reset and sham split twice.
    check(len(segments) == 8 + 4 + 2 * 2 * 2 * 4, "fork coverage")
    # Informative spans one parent + 16 queries, opposite likewise.
    # Steady is uninterrupted. Sham switches split the parent into three.
    check(segments[0][2] == [r for _, _, rows in segments[35:38] for r in rows], "sham trace drift")
    actual_steps = sum(len(rows) for _, _, rows in segments)
    check(actual_steps == 8 * (192 + sum(plan.gaps)) + 64, "update count")
    check(all(set(map(int, b["actions"])) <= set(bounds["possible"])
              for name, b in result["branches"].items() if name != "ablated"), "action outside ceiling")
    check(bounds["gap_variable"] or not any(g["switches"] for g in result["probes"]), "gap ceiling")
    check(bounds["gap_both"] or not any(g["both_correct"] for g in result["probes"]), "pair ceiling")
    message, truth = encode(model, segments)
    result.update(bounds=bounds, updates=actual_steps, input_sha256=digest(message), trace_sha256=digest(truth))
    return result, message, truth


def verify(inputs, expected, folder=None):
    source = HERE / "actor.cpp"
    for mode in BUILDS:
        with tempfile.TemporaryDirectory() as work:
            exe = p.stress.driver.old.opening.build(Path(work), mode, source, customize=p.stress.customize)
            identity = stamp(exe, mode, source, ("native.py", "protocol.py", "controls.py",
                                                "census.py", "PLAN.md"))
            got = subprocess.check_output([exe], input=inputs)
            check(got == expected, "native/Python trace mismatch in " + mode)
            if folder:
                save(folder / ("actor-" + mode + ".sources"), identity)
