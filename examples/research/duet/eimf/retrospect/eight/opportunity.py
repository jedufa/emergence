"""Replay each first entrant against a parent-table newborn through the first different action."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import summarize
from .witness import opportunity
from .native import Unavailable, compile_at, decode, pins, require, rules

END = 262144
# Uncompressed archive, minus the CSV header, rows sorted as bytes with LF.
ARCHIVE = {
    "G": (1723, "4e85db12679a570a9e120da2f79bf8eb2140513f3ebf713e1de0496d88d9888f"),
    "H": (485, "4aa5e689e32b9b3e005e2a687087433ae34382d9b52784cc6d60d7fb28c9f036"),
}
TRACE = r"""
if(ob.slots[j].gain && ob.slots[j].id==ob.gains[ob.slots[j].gain].serial)
    std::cout<<"W "<<id<<' '<<noise<<' '<<ob.slots[j].id<<' '<<(tick+1)<<' '
        <<cue<<' '<<paid<<' '<<u<<' '<<grab<<' '<<net<<' '<<x.energy<<'\n';
"""


def instrument(source):
    needle = "if(ob.slots[j].gain)ob.expose"
    require(source.count(needle) == 1, "UNSUPPORTED_MODEL")
    return source.replace(needle, TRACE + needle)


def _act(word, row, cue, paid):
    gather = word[row] >> (1 + cue) & 1
    delta = (6 if cue == paid else -10) if gather else -1
    return gather, delta, word[8 + 6*row + 2*(1 + cue) + (delta > 0)]


def compare(event, offers):
    """Offers belong only to the actual life. The alternative stops at disagreement."""
    child, parent = (tuple(map(int, event[k])) for k in ("code", "prior"))
    birth, end, reason = (event[k] for k in ("tick", "end", "removal"))
    require(1 <= birth <= (end or END) <= END and reason in (0, 1, 2))
    require((reason == 0) == (end == 0))
    require(len(offers) == event["decisions"] == (end or END) - birth)
    state = prior = children = 0
    energy = 64
    action = state_change = None
    for step, (tick, cue, paid, observed, take, delta, before) in enumerate(offers, 1):
        require(tick == birth + step and cue in (-1, 0, 1) and paid in (-1, 1))
        require(energy > 0 and energy == before and observed == state)
        actual, net, dest = _act(child, state, cue, paid)
        require((actual, net) == (take, delta))
        energy += net
        if action is None:
            other, alt, next_prior = _act(parent, prior, cue, paid)
            if actual != other:
                action = dict(step=step, tick=tick, energy=before, cue=cue, paid=paid,
                              child_row=state, parent_row=prior, child_takes=actual,
                              delta=net-alt, child_dies=energy <= 0, parent_dies=before+alt <= 0)
            elif energy > 0:
                prior = next_prior
                if state_change is None and dest != prior:
                    state_change = step
        state = dest
        if energy >= 128:
            children += 1
            energy -= 64
    require(children == event["children"] and (energy <= 0) == (reason == 1))
    if action:
        outcome = "positive" if action["delta"] > 0 else "negative"
    elif end == birth:
        outcome = "displaced_at_birth"
    else:
        outcome = ("censored", "same_to_death", "same_to_displacement")[reason]
    return dict(event, first_row_difference=state_change, first_choice=action, outcome=outcome)


def _replay(pool, data, expected, instrumented, tables):
    rows, trace = [], defaultdict(list)
    for line in data.splitlines(keepends=True):
        if line.startswith(b"W "):
            parts = line.split()
            require(len(parts) == 11)
            origin, arm, serial, *turn = map(int, parts[1:])
            require(origin == pool and arm in (0, 1))
            trace[arm, serial].append(turn)
        else:
            rows.append(line)
    evidence, census, records = decode(pool, b"".join(rows), expected, instrumented)
    evidence["transcript_sha256"] = sha256(data).hexdigest()
    result = summarize(evidence, census, records, tables, include_gains=True)
    for i, arm in enumerate(result["arms"]):
        arm["events"] = [compare(r, trace.pop((i, r["serial"]), [])) for r in arm["events"]]
    require(not trace)
    return result, records


def _scan(origins, jobs, expected, tables):
    with TemporaryDirectory(prefix="entrant-") as directory, ThreadPoolExecutor(jobs) as workers:
        for repeat in (False, True):
            group = [p for p in origins if (p >= 9300000) == repeat]
            if not group:
                continue
            binary, stamp = compile_at(Path(directory), tables, repeat, instrument)

            def read_one(pool):
                return subprocess.run([binary, str(pool), str(pool + 1)], check=True,
                                      timeout=180, capture_output=True).stdout

            for pool, data in zip(group, workers.map(read_one, group)):
                yield _replay(pool, data, expected, stamp, tables)


def _verify(records):
    for tag, (size, digest) in ARCHIVE.items():
        rows = [(",".join(rec[1:]) + "\n").encode() for rec in records if rec[0] == tag]
        require(len(rows) == size and sha256(b"".join(sorted(rows))).hexdigest() == digest,
                "GAIN_OR_CARRIER_MISMATCH")

def _counts(events):
    def group(rows):
        return dict(gains=len(rows), origins=len({x["pool"] for x in rows}),
                    retained=sum(x["terminal"] > 0 for x in rows),
                    carriers=sum(x["terminal"] for x in rows),
                    row_difference=sum(x["first_row_difference"] is not None for x in rows))

    results = {}
    for key in ("positive", "negative", "displaced_at_birth", "same_to_death",
                "same_to_displacement", "censored"):
        results[key] = group([event for event in events if event["outcome"] == key])
    actions = [e["first_choice"] for e in events if e["first_choice"] is not None]
    possible = {}
    for key in ("outside_offer_rules", "too_few_turns", "long_enough"):
        possible[key] = group([event for event in events if event["opportunity"]["category"] == key])
    return dict(**group(events), by_outcome=results, by_opportunity=possible,
                decisions_checked=sum(e["decisions"] for e in events),
                changed=len(actions), changed_after_row_difference=sum(
                    e["first_row_difference"] is not None and e["first_choice"] is not None
                    for e in events),
                changed_origins=len({e["pool"] for e in events if e["first_choice"]}),
                energy_difference=sum(a["delta"] for a in actions),
                child_death_avoided=sum(a["parent_dies"] and not a["child_dies"] for a in actions),
                child_death_incurred=sum(a["child_dies"] and not a["parent_dies"] for a in actions))


def aggregate(results, full, events=False):
    data = [e for x in results for arm in x["arms"] for e in arm["events"]]
    for event in data:
        event["opportunity"] = opportunity(event)
        if event["first_choice"]:
            proof = event["opportunity"]
            require(proof["category"] == "long_enough" and
                    len(proof["shortest"]) <= event["first_choice"]["step"])
    groups = []
    for repeat in (False, True):
        panel = [x for x in results if x["evidence"]["early"] == repeat]
        if not panel:
            continue
        for i in range(2):
            arms = [x["arms"][i] for x in panel]
            subset = [e for arm in arms for e in arm["events"]]
            groups.append(dict(panel="repeat" if repeat else "discovery", arm=arms[0]["arm"],
                               assigned=len(arms), births=sum(arm["births"] for arm in arms),
                               **_counts(subset)))
    by_mask = [dict(mask=m, **_counts([e for e in data if e["mask"] == m]))
               for m in sorted({e["mask"] for e in data})]
    result = dict(status="COMPLETE", scope="observed_life_until_first_different_action",
                  paired_origins=len(results), rows_matched=9*len(results),
                  births=sum(a["births"] for a in groups), full_archive_matched=full,
                  reference_languages=68, totals=_counts(data), panels=groups, masks=by_mask,
                  evidence=[x["evidence"] for x in results])
    if events:
        result["events"] = data
    return result


def build(pool=None, *, jobs=1, events=False):
    """Match all census digests. A full sweep also checks the historical gain and carrier archive."""
    try:
        require(type(jobs) is int and 1 <= jobs <= 8, "OUT_OF_SCOPE")
        expected = pins()
        require(pool is None or (type(pool) is int and pool in expected), "OUT_OF_SCOPE")
        origins = sorted(expected) if pool is None else [pool]
        records, results = [], []
        for result, rows in _scan(origins, jobs, expected, rules()):
            results.append(result)
            records.extend(rows)
        require([x["evidence"]["pool"] for x in results] == origins)
        if pool is None:
            _verify(records)
        return aggregate(results, pool is None, events)
    except Unavailable as exc:
        return dict(status="UNKNOWN", reason=str(exc))
    except (OSError, subprocess.SubprocessError):
        return dict(status="UNKNOWN", reason="UNAVAILABLE_INPUT_OR_CXX17")
