"""Fixed T1 engineering protocol. No scoring result participates in assignment."""
from collections import Counter
from hashlib import sha256

from ....eimf import protocol as detached, threshold
from ....eimf.records import digest, encode, require
from ..living import native as living

ENTRY = 57600
STOCK = 32
ARMS = ("switch", "steady", "scrambled", "sham", "reset1", "reset2")
SIGNS = (1, -1)
SUPPLIED = ("adaptive", "fixed")


def assignment(seed=None):
    """Use the archive's original sample, retaining losses. The default is fixed in file order."""
    groups, sampled, _ = living.assignments()
    if seed is None:
        seed = sampled[0]["seed"]
    for family, rows in groups.items():
        for row in rows:
            if row["seed"] == seed:
                return family, row
    raise ValueError("unregistered founding key")


def schedule(seed):
    # Reuse the archived T1 timing and cue order. Scramble *only* the
    # four middle consequences, with two good and two bad per packet.
    base = detached.schedule("T1", seed, 0)
    cues, noise = [], []
    for packet, (offers, _) in enumerate(base.packets):
        def draw(i):
            return sha256(encode(["duet.threshold.scrambled.v1", seed, packet, i])).digest()
        indices = sorted((i for i, (x, _) in enumerate(offers) if not x), key=draw)
        for i, (x, _) in enumerate(offers):
            cues.append(x // 16)
            noise.append(x > 0 or i in indices[:2])
    a, b = base.changes
    return dict(first=a-ENTRY, second=b-a, cues=cues, noise=noise)


def plan(family, origin):
    s = schedule(origin["seed"])
    cap = origin["capture"]
    return dict(schema="duet.living-threshold.v1", purpose="engineering", stock=STOCK,
                sample_tick=57596, entry_tick=ENTRY, seed=origin["seed"], family=family,
                uid=int(cap["agent"]) if cap else None, source_sha256=digest(origin),
                archive_sha256=living.PIN[family], schedule=s, arms=list(ARMS),
                polarities=list(SIGNS), supplied=list(SUPPLIED), window_ticks=16,
                probes=[0, -1, 1, 0], screen=dict(middle=6, of_middle=8, each_anchor=3, of_each=4),
                execution_authority=False)


def controls():
    """Fixture only. Conditional expression on imposed histories never proves acquisition."""
    raw = threshold._controls()
    shift = raw["negative_self_link"]
    fixed = raw["fixed_threshold"]

    def evaluate(pair):
        hit = threshold._classify(*[(row, True) for row in pair])
        return dict(actions=pair, verdict="SUPPORTED_EFFECT" if hit["qualified"] else "BELOW_TARGET")

    positive, negative = evaluate(shift), evaluate([fixed, fixed])
    require(positive["verdict"] == "SUPPORTED_EFFECT" and negative["verdict"] == "BELOW_TARGET",
            "threshold controls failed")
    return dict(scope="Constructed conditional readout only", constructed=positive, fixed=negative,
                histories=[[10, 50], [90, 50]], scents=[-16, 0, 16], learning="UNASSESSED")


def check_schedule(s):
    first, second = s["first"], s["second"]
    require(first in detached.DURATIONS and second in detached.DURATIONS and first != second,
            "phase lengths")
    require(len(s["cues"]) == len(s["noise"]) == first+second+16, "schedule length")
    for start in range(0, len(s["cues"]), 8):
        packet = list(zip(s["cues"][start:start+8], s["noise"][start:start+8], strict=True))
        require(Counter(packet) == {(-1, False): 2, (0, False): 2, (0, True): 2, (1, True): 2},
                "unbalanced middle control")
