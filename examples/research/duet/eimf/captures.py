"""Adapt small offline W32 capture panels. Input is always externally supplied."""

import re
from hashlib import sha256

from ..autopilot.lifetime import persistence as p
from ..autopilot.lifetime.reversal import native
from . import investigate as review
from . import observation, stream
from .records import digest, encode, integer, loads, record, require, seal, unseal


def _line(handle, limit, checksum=None):
    line = handle.readline(limit + 1)
    if isinstance(line, str):
        line = line.encode("ascii")
    require(type(line) is bytes and 0 < len(line) <= limit and line.isascii(),
            "expected one bounded ASCII JSON line")
    if checksum is not None:
        checksum.update(line)
    try:
        return loads(line.decode("ascii"))
    except RecursionError as exc:
        raise ValueError("invalid capture nesting") from exc


def _plan(handle):
    plan = _line(handle, 16384)
    record(plan, "study protocol assignments ticks")
    require(plan["protocol"] == observation.PROTOCOL, "expected W32 bounded64 protocol")
    study = plan["study"]
    require(type(study) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", study)
            and study.lower() != observation.ARCHIVE_STUDY, "expected external study identifier")
    origins, ticks = plan["assignments"], plan["ticks"]
    require(type(origins) is list and type(ticks) is list and 1 <= len(origins) <= 512
            and 1 <= len(ticks) <= 256 and len(origins) * len(ticks) <= 4096,
            "capture plan exceeds supported panel dimensions")
    observation._ids(origins, "origin")
    require(observation._ids(ticks, "tick") == ticks, "absolute ticks must be increasing")
    return plan


def _numbers(value, sizes, low, high):
    require(type(value) is str, "expected decimal capture string")
    tokens = value.split(" ") if value else []
    require(len(tokens) in sizes, "wrong capture vector length")
    for token in tokens:
        require(re.fullmatch(r"0|-?[1-9][0-9]{0,19}", token), "noncanonical capture integer")
    return [integer(int(token), low, high) for token in tokens]


def _capture(cap, tick, origin, seen):
    record(cap, "agent slot age site width actual alternative gain oldest_first prefix "
                "factual_hidden altered_hidden native_scores first_strand second_strand")

    def scalar(field, low, high):
        return _numbers(cap[field], (1,), low, high)[0]

    uid = scalar("agent", 1, min(2**64 - 1, 256 + 512 * tick))
    age = scalar("age", 7, min(128, tick))
    scalar("slot", 0, 511)
    scalar("site", 0, 1023)
    scalar("gain", 96, 96)
    width = scalar("width", 0, 6)
    choices = [scalar(k, 0, 6) for k in ("actual", "alternative")]
    history = _numbers(cap["oldest_first"], (7,), -1023, 1023)
    _numbers(cap["native_scores"], (7,), -(2**30), 2**30 - 1)
    prefix, factual, altered = [_numbers(cap[k], (width,), -1023, 1023)
                                for k in ("prefix", "factual_hidden", "altered_hidden")]
    strands = [_numbers(cap[k], p.OFFSETS, -3, 3) for k in ("first_strand", "second_strand")]
    require(max(map(len, strands)) == p.OFFSETS[width], "width disagrees with strands")
    identity = origin, uid
    if identity in seen:
        previous, old_age, old_history, old_prefix, old_strands = seen[identity]
        delta = tick - previous
        require(age == old_age + delta and strands == old_strands, "UID age or genome changed")
        if delta <= 7:
            require(old_history[delta:] == history[:7-delta], "inconsistent overlapping readings")
            model = native.Model(cap)
            state = tuple(old_prefix)
            for value in old_history[:delta]:
                state = model.step(state, value, False)
            require(list(state) == prefix, "inconsistent overlapping prefix")
    seen[identity] = tick, age, history, prefix, strands

    # Verify both post-history states and choices, including empty circuits.
    # Replay only the common bounded sequence used by this observation protocol.
    result = observation._paths(strands, p.OFFSETS[:width])
    distinct = history[0] != history[1]
    result.update(uid=uid, distinct_oldest=distinct, exposed=bool(width) and distinct)
    for values, flags in p.oracle(dict(cap, seed=str(origin)), p.SEQUENCES.index("bounded")):
        if values[2:4] == [0, 0]:
            require(values[4:4+2*width] == factual + altered and values[-2:] == choices,
                    "inconsistent controller reconstruction")
        if values[2:4] == [0, 64]:
            result.update(zip(observation.EFFECTS, flags, strict=True))
    return result


def _documents(handle):
    plan = _plan(handle)
    ticks, origins = tuple(plan["ticks"]), tuple(plan["assignments"])
    document = seal("observation.plan", plan)
    parent = document["sha256"]
    continuity = observation._Continuity()
    seen = {}
    yield document, {}
    for tick in ticks:
        evidence = sha256()
        rows, captures = [], {}
        for origin in origins:
            raw = _line(handle, 4096, evidence)
            require(type(raw) is dict, "expected an observation record")
            sampled = raw.get("status") == "sampled"
            record(raw, "origin tick status capture" if sampled else "origin tick status")
            require(integer(raw["tick"], 0, 2**64 - 1) == tick
                    and integer(raw["origin"], 0, 2**32 - 1) == origin, "unexpected origin or tick")
            row = dict(tick=tick, origin=origin, status=raw["status"])
            if sampled:
                captures[origin] = raw["capture"]
                row.update(_capture(raw["capture"], tick, origin, seen))
            observation._validate(row)
            continuity.observe(row)
            rows.append(row)
        if tick == ticks[-1]:
            require(not handle.readline(1), "unexpected trailing capture data")
        document = seal("observation.wave", dict(
            tick=tick, parent_sha256=parent, source_sha256=evidence.hexdigest(), observations=rows))
        parent = document["sha256"]
        yield document, captures


def archive():
    """Export the two original waves in the raw interchange format."""
    plan = dict(observation.archive_plan(), study="w32-archive-reexport",
                protocol=observation.PROTOCOL)
    yield plan
    for tick, name in zip(plan["ticks"], ("unselected", "longitudinal"), strict=True):
        source = observation._read(name + "/data/main.jsonl")
        for origin, line in zip(plan["assignments"], source.splitlines(), strict=True):
            entry = loads(line)
            require(entry["seed"] == origin, "archive assignment order")
            item = dict(origin=origin, tick=tick)
            if entry["capture"] is not None:
                require(entry["sample_active"], "capture claimed after extinction")
                item.update(status="sampled", capture=entry["capture"])
            else:
                item.update(status="no_eligible" if entry["sample_active"] else "extinct")
            yield item


def read(handle):
    """Convert one external panel to the ordinary stream protocol, wave by wave."""
    for document, _ in _documents(handle):
        yield document


def investigate(handle):
    """Apply the historical replay to new mixed draws without asserting provenance."""
    captures = {}
    wave_id = None

    def feed():
        nonlocal captures, wave_id
        for document, captures in _documents(handle):
            wave_id = document["sha256"]
            yield encode(document)

    for document in stream.read(feed()):
        report = unseal(document, "observation.report")
        require(report["evidence_status"] == "external_source_unverified", "external panels only")
        require(report["wave_sha256"] == wave_id, "capture and observation wave differ")
        draw = report["investigator"]["blind_draw"]
        cases = []
        for identity in draw:
            origin = identity["origin"]
            case = dict(identity)
            if identity["uid"] is not None:
                cap = captures[origin]
                require(int(cap["agent"]) == identity["uid"], "capture mismatch")
                case.update(review._replay(dict(cap, seed=str(origin))))
            cases.append(case)
        index = {r["origin"]: (g["reason"], r) for g in report["review"] for r in g["cases"]}
        for case in cases:
            reason, row = index[case["origin"]]
            case.update(reason=reason, status=row["status"])
            if row["status"] == "sampled":
                require(all((64 in case["difference_gaps"][k]) == row[k] for k in observation.EFFECTS),
                        "review disagrees with observation")
        yield seal("observation.investigation", dict(
            evidence_status=report["evidence_status"], report=document, draw_sha256=digest(draw),
            cases=cases, gaps=list(p.GAPS), learning="NOT_ASSESSED",
            scope="External W32 observations. Synthetic common inputs and fixed base scores. "
                  "No verification of source, sampling, physical reachability or utility."))
