"""Paired T1 and T2 opportunity schedules, for detached diagnostic use only."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import permutations

from .records import encode, integer, require

DURATIONS = (16, 24, 32, 40)
LENGTHS = tuple(permutations(DURATIONS, 2))
ARMS = ("informative", "stable", "unrelated", "omit_second", "delay_second",
        "sham", "reset", "reset_second")
TASKS = ("T1", "T2")
MODES = ("controlled", "autonomous", "replay_forced", "replay_choice")
STOCKS = ("32", "abundant")


@dataclass(frozen=True)
class Offer:
    tick: int
    cue: int
    target: int
    good: bool

    @property
    def middle(self):
        return self.cue == 0


@dataclass(frozen=True)
class Schedule:
    task: str
    origin: int
    repeat: int
    entry: int
    changes: tuple
    packets: tuple

    def regime(self, tick, positive, arm):
        first, second = self.changes
        if arm == "stable":
            return positive
        second += 8 * (arm == "delay_second")
        return positive ^ (tick >= first) ^ (arm != "omit_second" and tick >= second)

    def offers(self, positive, arm):
        require(type(positive) is bool and arm in ARMS, "invalid polarity or arm")
        for index, (packet, noise) in enumerate(self.packets):
            start = self.entry + index*8
            regime = self.regime(start, positive, arm)
            # An unrelated regime is drawn before any action, shared by
            # opposite targets. Its middle feedback cannot identify polarity.
            observed = noise if arm == "unrelated" else regime
            for j, (cue, ordinal) in enumerate(packet):
                target = 5 if cue > 0 or cue == 0 and regime else 0
                good = cue > 0 or cue == 0 and observed
                if self.task == "T2" and ordinal == 0:
                    if cue > 0 and observed:
                        good = False
                    elif cue < 0 and not observed:
                        good = True
                yield Offer(start+j, cue, target, good)

    def probes(self, change, positive):
        # Disposable branch, evaluated under the assigned informative rule.
        # If the next switch coincides with the fork it is not applied here.
        regime = positive ^ (change == 0)
        start = self.changes[change] + 16
        for offset, cue in enumerate((0, -16, 16, 0)):
            good = cue > 0 or cue == 0 and regime
            yield Offer(start+offset, cue, 5 if good else 0, good)

    def manifest(self):
        return dict(task=self.task, origin=self.origin, repeat=self.repeat, entry=self.entry,
                    changes=self.changes, end_exclusive=self.entry+8*len(self.packets),
                    branches=[dict(polarity=p, arm=arm,
                                   offers=[asdict(x) for x in self.offers(p == "ABA", arm)])
                              for p in ("ABA", "BAB") for arm in ARMS],
                    common_futures=[dict(polarity=p, switch=i+1,
                                         offers=[asdict(x) for x in self.probes(i, p == "ABA")])
                                    for p in ("ABA", "BAB") for i in range(2)])


def schedule(task, origin, repeat, entry=57600):
    """No simulation RNG or state. Opposite histories share cue order and timing."""
    require(task in TASKS, "unsupported task")
    integer(origin, 0, 2**32-1)
    integer(repeat, 0, 2**31-1)
    integer(entry, 0, 2**63-128)

    def draw(*address):
        return int.from_bytes(sha256(encode(["eimf.threshold.offers.v1", task, origin,
                                            repeat, entry, *address])).digest(), "big")

    a, b = LENGTHS[draw("durations") % len(LENGTHS)]
    multiplicities = (2, 4, 2) if task == "T1" else (3, 2, 3)
    offers = [(x, k) for x, count in zip((-16, 0, 16), multiplicities, strict=True)
              for k in range(count)]
    packets = []
    for i in range((a+b+16)//8):
        packet = tuple(sorted(offers, key=lambda x: draw("cue", i, *x)))
        packets.append((packet, bool(draw("noise", i) % 2)))
    return Schedule(task, origin, repeat, entry, (entry+a, entry+a+b), tuple(packets))
