"""Recheck a finished four-row census against historical rows and Python discovery."""

from hashlib import sha256
from pathlib import Path
import subprocess

from ...records import digest, encode, require
from .census import _check, _compiled, _plan, _pools, _prefix, _program, _raw, _rows
from .discover import search
from .machine import compare, step
from .replay import Unavailable, _inputs, _instrument, compiled, pins, replay

# A mixture of both panel boundaries, worked examples and interior origins.
SAMPLE = (6000000, 6000001, 6000003, 6000121, 6000154, 6000256, 6000511,
          7000000, 7000005, 7000287, 7000511, 7000512, 7000984, 7000985, 7001023)


def _records(work, pools, shifts=None):
    work = Path(work)
    require((work / "plan.json").is_file(), "expected an existing census checkpoint directory")
    seed = sha256(encode(_plan(work, _program()))).digest()
    index = pins()
    for pool in pools:
        require(type(pool) is int and pool in index, "expected a D2 pool")
        path = work / f"{pool}.d2z"
        require(path.is_file(), f"missing census checkpoint {pool}")
        raw, data, _ = _raw(path, pool, seed, None)
        evidence = _prefix(raw, pool, index[pool])
        if shifts is not None:
            _, rows, _ = _inputs(pool, shifts)
            _check(raw.startswith(b"".join(rows)), f"archive row mismatch in {pool}")
        yield evidence, path, sha256(data).digest()


def archive(work, shifts):
    """Direct byte comparison for all 4,608 records. Never fall back to digests."""
    require(shifts is not None, "supply the raw shifts archive")
    rows = [e for e, _, _ in _records(work, _pools(None, None), shifts)]
    return dict(pools=len(rows), archive_rows=3*len(rows), raw_tables_sha256=digest(rows))


def origins(work):
    """Emit the full unselected, digest-bound origin inventory for independent checks."""
    result = []
    for record in _records(work, _pools(None, None)):
        for _ in _rows(*record):
            pass
        result.append(record[0])
    return result


def crosscheck(work, pools=SAMPLE):
    """Compare every canonical key, word representative and family count on selected pools."""
    checks = []
    with compiled() as exe:
        for record in _records(work, pools):
            evidence, _, _ = record
            pool = evidence["pool"]
            native = [(key, r[0], r[1], r[2], r[4], r[3]) for key, _, r in _rows(*record)]
            reference = []
            lives, _ = replay(pool, binary=exe)
            expected = search(lives, limit=0, consume=reference.extend)
            del lives
            _check(native == sorted(reference), f"Python graph or family mismatch in {pool}")
            _check(expected["distinct_words"] == evidence["words"] and
                   expected["terminal"] == evidence["terminal"] and
                   all(evidence[k] == n for k, n in expected["summary"].items() if k != "selected"),
                   f"Python totals mismatch in {pool}")
            checks.append(evidence)
    return dict(pools=[row["pool"] for row in checks], rows=sum(r["graphs"] for r in checks),
                births=sum(r["births"] for r in checks), origins_sha256=digest(checks))


def _trace(pool, first, entry, lives):
    """Read the actual offers, then run the parental word from row zero to divergence."""
    serial, stop = entry["serial"], entry["first_difference"]
    archived, _, ledger = _inputs(pool, None)
    source = _instrument(archived)
    hook = "log.observe(j,tick+1,x,bit,gather,net);"
    place = "log.place(slot,tick+1);"
    _check(source.count(hook) == source.count(place) == source.count("    log.emit();") == 1,
           "trace hooks changed")
    source = source.replace(place, f"""
            if (log.pending=={first['serial']} || log.resident[slot]=={first['serial']} ||
                log.pending=={serial} || log.resident[slot]=={serial})
                std::cerr << "P " << tick+1 << ' ' << slot << ' ' << log.pending << ' '
                          << log.resident[slot] << ' ' << kid.g << ' ' << kid.sign << ' '
                          << kid.rule << '\\n';
            {place}""")
    source = source.replace("    log.emit();", "").replace(hook, f"""
            if (log.resident[j]=={serial} && tick<{stop})
                std::cerr << tick+1 << ' ' << j << ' ' << x.g << ' ' << x.state << ' '
                          << cue << ' ' << x.sign << ' ' << gather << ' ' << net << ' '
                          << x.energy << '\\n';
            {hook}""")
    with _compiled(source.encode()) as (exe, pin):
        _check(sha256(exe.read_bytes()).digest() == pin, "trace program mismatch")
        captured = subprocess.run([exe, str(pool)], capture_output=True, check=True, timeout=180)
    _check(sha256(captured.stdout).hexdigest() == ledger, "trace census mismatch")
    timeline, placements = [], []
    actual = shadow = 0
    energy = 64
    for line in captured.stderr.splitlines():
        if line.startswith(b"P "):
            tick, slot, kid, previous, word, sign, rule = map(int, line.split()[1:])
            x, y = lives[kid], lives[previous]
            _check((tick, slot, word) == (x.born, x.slot, x.word) and
                   (tick, slot, 2) == (y.end, y.slot, y.cause), "placement trace mismatch")
            placements.append(dict(tick=tick, slot=slot, serial=kid, replaces=previous,
                                   word=str(word), sign=sign, rule=rule))
            continue
        tick, slot, word, row, cue, paying, eat, net, before = map(int, line.split())
        _check((tick, slot, word, row, before) == (entry["tick"]+len(timeline)+1, entry["slot"],
               int(entry["word"]), actual, energy), "child trace mismatch")
        symbol = {-1: "A", 0: ".", 1: "B"}[cue]
        if cue != paying:
            symbol = symbol.lower()
        action, child_next = step(word, actual, symbol)
        copied, copy_next = step(int(entry["before"]), shadow, symbol)
        reward = 8 if cue == paying else -8
        _check(action == eat and net == -1 + action*(reward-1) and
               (action != copied) == (tick == stop), "action trace mismatch")
        timeline.append(dict(tick=tick, offer=symbol, energy=energy,
                             child_row=actual, copy_row=shadow, child_action=action, copy_action=copied,
                             child_net=net, copy_net=-1 + copied*(reward-1)))
        actual, shadow = child_next, copy_next
        energy += net
    _check(len(timeline) == stop-entry["tick"], "incomplete offer trace")
    _check(len(placements) == 4 and [x["replaces"] for x in placements[1::2]] ==
           [first["serial"], serial], "incomplete placement trace")
    return dict(trace_program_sha256=sha256(source.encode()).hexdigest(), turns=timeline,
                placements=placements)


def case():
    """Post hoc example. Compare first arrival and first retained entry, then stop at divergence."""
    pool, target = 6000154, "tracker:3"
    try:
        lives, evidence = replay(pool)
        result = search(lives, target, limit=512)
        _check(result["examples"], "expected tracker absent")
        first = result["examples"][0]
        retained = next((x for x in result["examples"] if x["fate"] == "retained"), None)
        _check(result["founders"] == 0 and first["end"] == first["tick"] and
               retained and retained["tick"] > first["tick"] and retained["first_difference"],
               "expected reentry not recovered")
        _check(compare(first["word"], retained["word"])["verdict"] == "MATCH" and
               compare(first["word"], target)["verdict"] == "MATCH", "rule identity mismatch")
        return dict(status="COMPLETE", evidence=evidence, target=target, summary=result["summary"],
                    terminal=result["terminal"], first=first, first_retained=retained,
                    **_trace(pool, first, retained, lives))
    except Unavailable as exc:
        return dict(status="UNKNOWN", reason=exc.args[0], detail=exc.args[1])
    except (OSError, subprocess.SubprocessError):
        return dict(status="UNKNOWN", reason="REPLAY_FAILED", detail="check C++17 runtime")
