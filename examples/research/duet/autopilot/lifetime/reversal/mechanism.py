"""Verify the two scalar reductions in native code and intervene on the first loop."""

import argparse
import json

from . import bounds, census, native, protocol as q
from .census import HERE, check, digest, save


def disable_first(cap):
    edited = dict(cap)
    for k in ("first_strand", "second_strand"):
        strand = cap[k].split()
        if strand:
            strand[9] = "0"
            edited[k] = " ".join(strand)
    return edited


def gaps(model, plan, segments):
    rows = []
    for branch in q.HISTORIES:
        actor = native.Actor(model, False, segments)
        for i, key in enumerate(plan.cues):
            action = actor.present(q.CUES[plan.family][key])
            actor.receive(q.earned(action, plan.target(key, i, branch)))
            if i + 1 in q.GAP_AFTER:
                before = actor.hidden()
                n = plan.gaps[q.GAP_AFTER.index(i + 1)]
                for _ in range(n):
                    actor.receive(q.NEUTRAL)
                choices = [actor.fork(False).present(cue) for cue in q.CUES[plan.family]]
                rows.append(dict(branch=branch, gap=n, before=before, after=actor.hidden(), choices=choices))
    return rows


def replay():
    messages, truth, records = bytearray(), bytearray(), []
    for family, seed in (("level", 1782673448), ("order", 1793302850)):
        row = next(r for r in census.read(HERE / "data", family) if r["seed"] == seed)
        cap, plan = row["capture"], q.schedule(seed, family)
        model = native.Model(cap)
        cert = bounds.scalar_certificate(model, plan)
        check(cert and cert["excluded"], "missing reduction")
        segments = []
        patterns = {}
        for h in range(-1023, 1024):
            start = ((h,) + (0,) * (model.n - 1) if cert["rule"] == "first-row"
                     else tuple(v * h for v in model.sense))
            results = []
            for cue in q.CUES[family]:
                actor = native.Actor(model, False, segments, start)
                results.append(actor.present(cue))
                if cert["rule"] == "first-row":
                    check(actor.hidden()[0] == max(h, cue[0] - 1023), "level reduction")
                else:
                    check(actor.hidden() == tuple(v * actor.hidden()[0] for v in model.sense),
                          "signed copy invariant")
            key = "".join(map(str, results))
            patterns[key] = patterns.get(key, 0) + 1
        check(patterns == cert["patterns"], "scalar reduction mismatched")
        data, oracle = native.encode(model, segments)
        messages.extend(data)
        truth.extend(oracle)
        record = dict(seed=seed, uid=int(cap["agent"]), patterns=patterns, certificate=cert)
        if family == "level":
            for label, source in (("intact", cap), ("sham", dict(cap)), ("without_first", disable_first(cap)),
                                  ("restored", dict(cap))):
                segments = []
                current = native.Model(source)
                gap_records = gaps(current, plan, segments)
                data, oracle = native.encode(current, segments)
                messages.extend(data)
                truth.extend(oracle)
                record[label] = dict(gaps=gap_records, input_sha256=digest(data), trace_sha256=digest(oracle))
            check(record["intact"] == record["sham"] == record["restored"], "restoration mismatch")
            check(all(g["choices"] == [0] * 4 for g in record["without_first"]["gaps"]), "withdrawal")
        records.append(record)
    native.verify(messages, truth)
    return dict(records=records, updates=truth.count(b"\n"), input_sha256=digest(messages),
                trace_sha256=digest(truth), builds=list(census.BUILDS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    result = replay()
    path = HERE / "data/mechanism.json"
    payload = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    if args.record:
        save(path, payload)
    else:
        check(path.read_bytes() == payload, "stored reduction drift")
    print(result["updates"], result["trace_sha256"])
