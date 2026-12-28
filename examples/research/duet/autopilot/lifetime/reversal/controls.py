"""Synthetic strategies for testing the reader, independent of evolved controllers."""

import argparse
from itertools import combinations
import json
from math import sqrt
from pathlib import Path

from . import protocol as task
from .census import FAMILIES, check, digest, emit, save

SHORTCUTS = ("fixed", "periodic", "random", "cue-only", "threshold", "win-stay")
NEGATIVE = SHORTCUTS + ("finite", "miss")
POSITIVE = ("one-shot", "inference")
KINDS = NEGATIVE + POSITIVE
SETS = {"development": (12001, 24), "held-out": (9020001, 100)}
# Candidate maps have exactly two rewarding gather cues. They do not contain
# the sampled association or the times of either reversal.
MAPS = tuple(frozenset(pair) for pair in combinations(range(4), 2))


class Strategy:
    """Uses the delivered cue pair, its own choice and subsequent feedback.

    The synthetic controls know how to parse the two cue readings and the
    feedback channel. They are unconstrained software, not proposed genotypes.
    """

    uid = 1

    def __init__(self, kind, alphabet, tape, fixed):
        self.kind, self.alphabet, self.tape, self.fixed = kind, alphabet, tape, fixed
        self.i = self.elapsed = self.last = self.action = 0
        self.table = {}
        self.hypotheses = MAPS
        self.pending = None

    def fork(self, clear):
        actor = Strategy(self.kind, self.alphabet, self.tape, self.fixed)
        actor.i, actor.elapsed = self.i, self.elapsed
        if not clear:
            actor.last, actor.action = self.last, self.action
            actor.table, actor.hypotheses = self.table.copy(), self.hypotheses
        return actor

    def present(self, cue):
        check(self.pending is None, "unfinished choice")
        key = self.alphabet.index(cue)
        self.elapsed += 2
        self.pending = key
        k = self.kind
        if k == "random":
            action = self.tape[self.i]
        elif k == "fixed":
            action = 5
        elif k == "miss":
            action = 3
        elif k == "cue-only":
            action = 5 * (key in self.fixed)
        elif k == "threshold":
            action = 5 * (cue[-1] > 48)
        elif k == "periodic":
            action = 5 * ((self.i // 2) % 2)
        elif k == "win-stay":
            action = self.last
        elif k == "inference":
            votes = sum(key in mask for mask in self.hypotheses)
            action = 5 * (2 * votes > len(self.hypotheses))
        elif k in ("one-shot", "finite"):
            at, action = self.table.get(key, (0, 0))
            if k == "finite" and self.elapsed - at >= 18:
                action = 0
        else:
            raise ValueError("unknown control")
        self.action = action
        self.i += 1
        return action

    def receive(self, value):
        self.elapsed += 1
        if self.pending is None:
            check(value == task.NEUTRAL, "unexpected unpaired feedback")
            return
        key, self.pending = self.pending, None
        if value == task.NEUTRAL:
            return
        inferred = self.action if value == task.HIGH else 5 - self.action
        if self.kind in ("one-shot", "finite"):
            self.table[key] = (self.elapsed, inferred)
        elif self.kind == "win-stay":
            self.last = inferred
        elif self.kind == "inference":
            def compatible(masks):
                return tuple(mask for mask in masks if (key in mask) == (inferred == 5))
            surviving = compatible(self.hypotheses)
            if not surviving:
                # A contradiction may signal a global reversal. Try complementing
                # all current hypotheses. No schedule or oracle truth is used.
                universe = frozenset(range(4))
                surviving = compatible(tuple(universe - mask for mask in self.hypotheses))
            self.hypotheses = surviving

    def hidden(self):
        if self.kind == "finite":
            return sorted((k, v) for k, v in self.table.items() if self.elapsed - v[0] < 18)
        if self.kind == "inference":
            return [sorted(mask) for mask in self.hypotheses]
        return self.last, sorted(self.table.items())

    def scores(self):
        # Synthetic probes return the emitted action only, without motor scores.
        return None


def factory(plan, kind):
    rng = task.stream(plan.seed, plan.family, "policy-" + kind)
    tape = tuple(rng.choice(task.TASK) for _ in range(65))
    fixed = rng.choice(MAPS)
    return lambda _: Strategy(kind, task.CUES[plan.family], tape, fixed)


def shortcuts(plan):
    measured = {}
    for kind in SHORTCUTS:
        actor = factory(plan, kind)(False)
        events, _ = task.play(plan, "informative", actor, [])
        task.audit(plan, events, actor.uid, "informative", events)
        measured[kind] = task.measure(plan, events, "informative")
    return measured


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    center = p + z**2 / (2 * n)
    half = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [round(max(0., center - half) / (1 + z**2 / n), 8),
            round(min(1., (center + half) / (1 + z**2 / n)), 8)]


def calibrate(split):
    start, n = SETS[split]
    result = dict(split=split, start=start, n_per_strategy=n, families={}, version=1,
                  scope="synthetic reader calibration only")
    for family in FAMILIES:
        counts = {kind: dict(flags=0, flags_with_margins=0, covered=0, net_positive=0,
                             margins_met={name: 0 for name in ("shuffled", "noise", "shortcut")})
                  for kind in KINDS}
        evidence = bytearray()
        for seed in range(start, start + n):
            plan = task.schedule(seed, family)
            runs = {kind: task.evaluate(plan, 1, factory(plan, kind)) for kind in KINDS}
            rivals = [runs[k]["branches"]["informative"] for k in SHORTCUTS]
            for kind, score in runs.items():
                score["margins"] = task.margins(score["branches"], rivals)
                count = counts[kind]
                count["net_positive"] += score["branches"]["informative"]["net"] > 0
                for name, delta in score["margins"]["deltas"].items():
                    count["margins_met"][name] += min(delta) >= 2
                count["flags"] += score["screen"]
                count["flags_with_margins"] += score["screen"] and score["margins"]["passes"]
                count["covered"] += all(len(b["actions"]) == 64 for b in score["branches"].values())
            evidence.extend(emit(dict(plan=vars(plan), runs=runs)))
        for kind, count in counts.items():
            pos = kind in POSITIVE
            flags = count["flags"]
            count.update(known_positive=pos, flag_interval95=wilson(flags, n),
                         coverage_interval95=wilson(count["covered"], n),
                         target_met=count["covered"] >= .9 * n and
                         (flags >= .9 * n if pos else flags <= .05 * n))
        result["families"][family] = dict(counts=counts, evidence_sha256=digest(evidence))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", choices=SETS, required=True)
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    report = calibrate(args.split)
    save(args.folder / (args.split + ".json"), (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    for name, result in report["families"].items():
        print(name, {k: (v["flags"], v["flags_with_margins"]) for k, v in result["counts"].items()})
