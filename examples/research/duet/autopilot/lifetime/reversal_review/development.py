"""One-worker development audit. Share only the native recurrence build and world."""

from pathlib import Path
import subprocess
import tempfile

from examples.research.duet.experience.duplication.recurrence import stress
from .observer import Controller, digest, require

HERE = Path(__file__).resolve().parent
SAMPLE = 57596


def build(work):
    opening = stress.driver.old.opening
    source = HERE / "replay.cpp"
    exe = opening.build(work, "main", source, customize=stress.customize)
    root = work / "main-source"
    deps = subprocess.check_output(["g++", "-std=c++20", "-DDUET_UNITS=2", "-MM",
                                    source.relative_to(opening.REPO)], cwd=root, text=True)
    names = {(root / p).resolve().relative_to(root) for p in deps.replace("\\\n", " ").split()[1:]}
    sources = "".join(f"{digest((root / p).read_bytes())}  {p}\n" for p in sorted(names))
    return exe, sources.encode()


def rank(seed, uid):
    """Native Philox draw specialized to 32-bit UIDs, operation and draw zero."""
    require(0 < uid < 2**32, "rank UID")
    domain = 0x71dfee
    x, y, z, w = uid, domain << 7, domain, (uid << 13 | uid >> 19) % 2**32
    for r in range(10):
        hi, lo = divmod(x * 0xd2511f53, 2**32)
        other_hi, other_lo = divmod(z * 0xcd9e8d57, 2**32)
        x, y = other_hi ^ y ^ ((seed + r * 0x9e3779b9) % 2**32), other_lo
        z, w = hi ^ w ^ ((1 + r * 0xbb67ae85) % 2**32), lo
    return x ^ y ^ z ^ w


def sample(occupant):
    data, left, right, hidden, history = occupant
    uid, slot, born, age, site, actual, gain, *base = data
    require(len(history) == age == SAMPLE - born - 1 and 7 <= age <= 128, "history length")
    net = Controller(left, right, base, gain)
    prefix = net.advance(net.zero, history[:-7])
    factual = net.advance(prefix, history[-7:])
    altered = net.advance(prefix, [history[-6], *history[-6:]])
    require(factual == tuple(hidden) and net.choose(factual)[0] == actual, "birth-to-action replay")

    def vector(v):
        return " ".join(map(str, v))
    return dict(agent=str(uid), slot=str(slot), age=str(age), site=str(site), gain=str(gain),
                actual=str(actual), alternative=str(net.choose(altered)[0]), width=str(len(hidden)),
                native_scores=vector(base), first_strand=vector(left), second_strand=vector(right),
                factual_hidden=vector(hidden), altered_hidden=vector(altered),
                prefix=vector(prefix), oldest_first=vector(history[-7:]))


def reconstruct(raw, frame_digest, prior_digest):
    lines = raw.decode("ascii").splitlines()
    seed, ticks, decisions, births, active, paid = map(int, lines.pop().split())
    require((ticks > SAMPLE) == bool(lines) and 0 < ticks <= 57600
            and (ticks == 57600 or not active), "development horizon")
    roster, candidates = [], {}
    uids, slots = set(), set()
    for line in lines:
        person = [list(map(int, cell.split())) for cell in line.split(",")]
        uid, slot, born, age = person[0][:4]
        require(0 <= slot < 512 and slot not in slots and uid not in uids, "duplicate occupant")
        slots.add(slot)
        uids.add(uid)
        require(age == SAMPLE - born - 1 and 0 <= age <= 511 and 256 < uid <= 256 + births,
                "birth tick")
        if 7 <= age <= 128:
            roster.append([uid, slot, age, rank(seed, uid)])
            candidates[uid] = person
    chosen = min(roster, key=lambda x: (x[3], x[0])) if roster else None
    occupant = candidates[chosen[0]] if chosen else None
    row = dict(seed=seed, ticks=ticks, decisions=decisions, births=births, end_active=active,
               paid=paid, sample_active=len(lines), eligible=len(roster), roster=roster,
               capture=sample(occupant) if occupant else None, frame_sha256=frame_digest,
               prior_sha256=prior_digest)
    evidence = dict(raw_sha256=digest(raw), history=occupant[-1] if occupant else None)
    return row, evidence


def develop(exe, seed):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "world"
        raw = subprocess.check_output([exe, path], input=f"{seed}\n".encode())
        frame_digest = digest(path.with_suffix(".end").read_bytes())
        prior_digest = digest(path.with_suffix(".end.prior").read_bytes())
    row, evidence = reconstruct(raw, frame_digest, prior_digest)
    require(row["seed"] == seed, "development seed")
    return row, evidence
