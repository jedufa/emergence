"""Independent calibration of opposite-assignment margins on synthetic strategies."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from . import controls, protocol as q
from .census import FAMILIES, check, digest, emit, save

CHALLENGES = ("anticipated", "scalar-clock")
KINDS = controls.KINDS + CHALLENGES
SETS = {"development": controls.SETS["development"], "held-out": (18100001, 100)}


class Shortcut:
    """These clocks read cues or count scalar updates and ignore all outcomes."""

    uid = 1

    def __init__(self, kind, alphabet, mapping):
        self.kind, self.alphabet, self.mapping = kind, alphabet, mapping
        self.i = self.elapsed = self.action = 0

    def fork(self, clear):
        new = Shortcut(self.kind, self.alphabet, self.mapping)
        new.i, new.elapsed = self.i, self.elapsed
        return new

    def present(self, cue):
        self.elapsed += 2
        if self.kind == "anticipated":
            self.action = 5 * ((self.alphabet.index(cue) in self.mapping) ^ (16 <= self.i < 36))
        elif self.kind == "scalar-clock":
            self.action = 5 * (self.i > 0 and self.elapsed % 2 == 0)
        else:
            raise ValueError("unknown clock")
        self.i += 1
        return self.action

    def receive(self, value):
        self.elapsed += 1

    def hidden(self):
        return self.i, self.elapsed

    def scores(self):
        return None


def factory(plan, kind):
    if kind not in CHALLENGES:
        return controls.factory(plan, kind)
    mapping = q.stream(plan.seed, plan.family, "anticipation").choice(controls.MAPS)
    return lambda _: Shortcut(kind, q.CUES[plan.family], mapping)


def mirror(plan):
    return replace(plan, gather=tuple(k for k in range(4) if k not in plan.gather))


def totals(left, right, branch):
    return [a + b for a, b in zip(left[branch]["post"], right[branch]["post"], strict=True)]


def comparison(left, right, shortcuts):
    check(left["informative"] == right["opposite"] and left["opposite"] == right["informative"],
          "orientation mismatch")
    check(left["noise"]["actions"] == right["noise"]["actions"], "noise drift")
    info = totals(left, right, "informative")
    rivals = {b: totals(left, right, b) for b in ("scrambled", "noise")}
    rivals["shortcut"] = [max(v[i] for v in shortcuts.values()) for i in range(2)]
    check(max(rivals["noise"]) <= 16, "shared noise should erase association")
    deltas = {name: [a - b for a, b in zip(info, scores, strict=True)] for name, scores in rivals.items()}
    net = all(b["informative"]["net"] > 0 for b in (left, right))
    return dict(passes=net and all(min(v) >= 4 for v in deltas.values()), net=net, deltas=deltas)


def scenario(plan):
    other = mirror(plan)
    pairs = {}
    evidence = bytearray()
    for kind in KINDS:
        a, b = [q.evaluate(p, 1, factory(p, kind)) for p in (plan, other)]
        check(a["screen"] == b["screen"], "screen asymmetry")
        pairs[kind] = a, b
        evidence.extend(emit((kind, a, b)))
    rivals = {k: totals(a["branches"], b["branches"], "informative")
              for k, (a, b) in pairs.items() if k in controls.SHORTCUTS}
    for name in controls.SHORTCUTS:
        if name != "win-stay":
            check(rivals[name] == [16, 16], "fixed strategy imbalance")
    runs = {}
    for kind, (a, b) in pairs.items():
        score = comparison(a["branches"], b["branches"], rivals)
        single = q.margins(a["branches"], [pairs[k][0]["branches"]["informative"] for k in rivals])
        score.update(screen=a["screen"], old=single["passes"],
                     optimistic=all(min(a["branches"]["informative"][k]) >= threshold
                                    for k, threshold in (("post", 12), ("last", 6))))
        runs[kind] = score
    return dict(records_sha256=digest(evidence), results=runs)


def calibrate(split):
    start, n = SETS[split]
    result = dict(start=start, n_per_family=n, split=split, families={},
                  scope="v1.1 matched synthetic diagnostic, no evolved origins")
    for family in FAMILIES:
        records = [scenario(q.schedule(index, family)) for index in range(start, start + n)]
        rows = {}
        for kind in KINDS:
            scores = [r["results"][kind] for r in records]
            flags = sum(r["screen"] and r["passes"] for r in scores)
            positive = kind in controls.POSITIVE
            rows[kind] = dict(positive=positive, coverage=len(scores), flags=flags,
                              interval95=controls.wilson(flags, n),
                              target_met=len(scores) >= .9 * n and
                              (flags >= .9 * n if positive else flags <= .05 * n),
                              optimistic=sum(r["optimistic"] for r in scores),
                              screen=sum(r["screen"] for r in scores),
                              original=sum(r["screen"] and r["old"] for r in scores),
                              net=sum(r["net"] for r in scores),
                              margins={name: sum(min(r["deltas"][name]) >= 4 for r in scores)
                                       for name in ("shortcut", "scrambled", "noise")})
        result["families"][family] = dict(records_sha256=digest(emit(records)), rows=rows)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", choices=SETS, required=True)
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    report = calibrate(args.split)
    save(args.folder / ("paired-" + args.split + ".json"),
         (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    for name, result in report["families"].items():
        print(name, {k: (v["original"], v["flags"]) for k, v in result["rows"].items()})
