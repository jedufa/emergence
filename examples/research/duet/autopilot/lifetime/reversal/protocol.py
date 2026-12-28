"""Reversal v1. Deterministic task, interventions and observer for seven actions."""

from dataclasses import dataclass
from random import Random

from .census import BRANCHES, FAMILIES, check, digest, emit

CUES = {
    "level": ((24, 24), (40, 40), (56, 56), (72, 72)),
    "order": ((24, 24), (24, 72), (72, 24), (72, 72)),
}
GAP_AFTER = (28, 48)
HISTORIES = ("informative", "opposite")
TASK = (0, 5)
LOW, NEUTRAL, HIGH = 12, 48, 84


def stream(seed, family, domain):
    return Random(int(digest(f"duet-reversal-v1/{family}/{seed}/{domain}".encode()), 16))


@dataclass(frozen=True)
class Schedule:
    seed: int
    family: str
    cues: tuple
    gather: tuple
    changes: tuple
    gaps: tuple

    def target(self, cue, index, branch):
        flip = branch == "opposite"
        if branch != "steady":
            flip ^= self.changes[0] <= index < self.changes[1]
        return TASK[int((cue in self.gather) ^ flip)]


def schedule(seed, family):
    check(type(seed) is int and seed > 0 and family in FAMILIES, "scenario")
    order = stream(seed, family, "packets")
    cues = tuple(k for _ in range(16) for k in order.sample(range(4), 4))
    mapping = stream(seed, family, "map")
    gather = (tuple(sorted(mapping.sample(range(4), 2))) if family == "level"
              else mapping.choice(((0, 3), (1, 2))))
    switches = stream(seed, family, "changes")
    gap = stream(seed, family, "gaps")
    return Schedule(seed, family, cues, gather, (switches.choice((16, 20)), switches.choice((36, 40))),
                    (gap.randint(19, 25), gap.randint(19, 25)))


def earned(choice, target):
    return NEUTRAL if choice not in TASK else HIGH if choice == target else LOW


def yoke(plan, branch, original):
    if branch == "noise":
        rng = stream(plan.seed, plan.family, "noise")
        return [rng.choice((LOW, HIGH)) for _ in range(64)]
    if branch == "scrambled":
        feedback = [event.feedback for event in original]
        stream(plan.seed, plan.family, "shuffle").shuffle(feedback)
        return feedback
    return None


@dataclass(frozen=True)
class Event:
    elapsed: int
    uid: int
    cue: tuple
    choice: int
    feedback: int
    births: int = 0
    mutations: int = 0


def probe(actor, plan):
    # Each query begins from the same unaltered post-gap state.
    # No feedback at the probes and no writes to the main trajectory.
    rows = []
    for clear in (False, True):
        for cue in CUES[plan.family]:
            fork = actor.fork(clear)
            action = fork.present(cue)
            rows.append((action, fork.hidden(), fork.scores()))
    return rows


def play(plan, branch, actor, original):
    override = yoke(plan, branch, original)
    events, probes = [], []
    elapsed = 0
    for i, key in enumerate(plan.cues):
        if i in plan.changes and branch in ("reset", "sham"):
            actor = actor.fork(branch == "reset")
        cue = CUES[plan.family][key]
        choice = actor.present(cue)
        feedback = override[i] if override else earned(choice, plan.target(key, i, branch))
        actor.receive(feedback)
        events.append(Event(elapsed + 2, actor.uid, cue, choice, feedback))
        elapsed += 3
        if i + 1 in GAP_AFTER:
            delay = plan.gaps[GAP_AFTER.index(i + 1)]
            for _ in range(delay):
                actor.receive(NEUTRAL)
            elapsed += delay
            if branch in HISTORIES:
                probes.append(probe(actor, plan))
    return events, probes


def audit(plan, events, uid, branch, original):
    check(len(events) == 64 and branch in BRANCHES, "branch coverage")
    override = yoke(plan, branch, original)
    for i, event in enumerate(events):
        check(event.uid == uid and event.births == event.mutations == 0, "identity or turnover")
        elapsed = 3 * i + 2 + sum(g for pos, g in zip(GAP_AFTER, plan.gaps) if i >= pos)
        check(event.elapsed == elapsed and elapsed < 242, "timing")
        check(type(event.choice) is int and 0 <= event.choice <= 6, "choice")
        check(event.cue == CUES[plan.family][plan.cues[i]], "cue")
        target = plan.target(plan.cues[i], i, branch)
        check(event.feedback == (override[i] if override else earned(event.choice, target)), "feedback")


def latency(hits):
    return next((i for i in range(8, 17) if sum(hits[i - 8:i]) >= 6), None)


def measure(plan, events, branch):
    hits = [e.choice == plan.target(plan.cues[i], i, branch) for i, e in enumerate(events)]
    windows = [hits[i:i + 16] for i in plan.changes]
    return dict(actions="".join(str(e.choice) for e in events),
                feedback="".join({LOW: "-", NEUTRAL: ".", HIGH: "+"}[e.feedback] for e in events),
                hits=sum(hits), net=2 * sum(hits) - len(hits), misses=sum(e.choice not in TASK for e in events),
                first=[sum(w[:8]) for w in windows], last=[sum(w[8:]) for w in windows],
                post=[sum(w) for w in windows], latency=[latency(w) for w in windows])


def compare(plan, probes):
    result = []
    for j, index in enumerate(GAP_AFTER):
        left, right = (probes[b][j] for b in HISTORIES)
        check(len(left) == len(right) == 8 and left[4:] == right[4:], "reset did not converge")
        pairs = list(zip(left[:4], right[:4], strict=True))
        correct = sum(l[0] == plan.target(k, index, "informative") and
                      r[0] == plan.target(k, index, "opposite") for k, (l, r) in enumerate(pairs))
        result.append(dict(both_correct=correct, hidden=sum(l[1] != r[1] for l, r in pairs),
                           scores=sum(l[2] != r[2] for l, r in pairs),
                           switches=sum(l[0] != r[0] for l, r in pairs),
                           actions=["".join(str(t[0]) for t in values)
                                    for values in (left[:4], right[:4], left[4:])]))
    return result


def screen(branches, gaps):
    return (len(gaps) == 2 and all(r["both_correct"] >= 3 for r in gaps) and
            all(min(branches[b]["post"]) >= 12 and min(branches[b]["last"]) >= 6 for b in HISTORIES))


def margins(branches, shortcuts):
    check(bool(shortcuts), "no shortcuts")
    test = branches["informative"]
    opponents = dict(shuffled=branches["scrambled"]["post"], noise=branches["noise"]["post"],
                     shortcut=[max(s["post"][i] for s in shortcuts) for i in range(2)])
    delta = {k: [a - b for a, b in zip(test["post"], v, strict=True)] for k, v in opponents.items()}
    return dict(deltas=delta, passes=test["net"] > 0 and min(min(v) for v in delta.values()) >= 2)


def evaluate(plan, uid, factory):
    original, branches, probes = [], {}, {}
    for branch in BRANCHES:
        events, inquiry = play(plan, branch, factory(branch == "ablated"), original)
        audit(plan, events, uid, branch, original)
        if branch == "informative":
            original = events
        if branch == "sham":
            check(events == original, "sham changed behavior")
        if branch in HISTORIES:
            probes[branch] = inquiry
        branches[branch] = measure(plan, events, branch)
    gaps = compare(plan, probes)
    return dict(branches=branches, probes=gaps, screen=screen(branches, gaps),
                probe_sha256=digest(emit(probes)))
