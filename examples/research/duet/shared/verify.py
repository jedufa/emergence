"""Bounded same-machine comparisons via the ordinary science run front door.

This is an experimental engineering gate. Every invocation uses fresh roots.
No admission retries or device substitution. Each panel owns its own report.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

from . import science


def scores(assessment):
    """Compare measurements without comparing route-specific attestations."""
    def measured(value):
        if isinstance(value, dict):
            return {k: measured(v) for k, v in value.items()
                    if k not in ("route", "assignment_sha256", "study_sha256", "plan_sha256")}
        if isinstance(value, list):
            return [measured(x) for x in value]
        return value
    return {k: measured(assessment[k]) for k in (
        "assignments", "detached", "genomes", "assessment", "candidate", "counterevidence")}


def compare(left, right, *, trace):
    for key in ("semantic_sha256", "source_sha256"):
        if left[key] != right[key]:
            raise ValueError(f"{key} mismatch")
    if left["route_id"] == right["route_id"]:
        raise ValueError("two different native routes required")
    a, b = left["result"], right["result"]
    for x, y in zip(a["worlds"], b["worlds"], strict=True):
        identity = (x["origin"], x["arm"])
        if identity != (y["origin"], y["arm"]):
            raise ValueError("reordered assignments")
        if trace:
            for t, (u, v) in enumerate(zip(x["trajectory"], y["trajectory"], strict=True), 1):
                if u != v:
                    raise ValueError(f"first different post-tick digest {identity} tick={t}")
        # A compact uninterrupted control has no history or checkpoint schedule.
        for key in x.keys() | y.keys():
            if trace or key not in ("history", "checkpoints", "trajectory"):
                if x[key] != y[key]:
                    raise ValueError(f"assignment {identity} differs at {key}")
    if trace and scores(left["assessment"]) != scores(right["assessment"]):
        raise ValueError("EIMF scientific result mismatch")


def execute(req):
    start = time.monotonic()
    record = science.run(req)
    wall = time.monotonic()-start
    if not record["ok"] or record["cleanup"] != "COMPLETED" or record["status"] != "COMPLETED":
        raise RuntimeError(f"preserved {record.get('campaign_id')} {record['status']} {record.get('error')}")
    result = record["result"]
    rows = result["worlds"]
    if len(rows) != len(req["origins"])*len(req["arms"]):
        raise ValueError("missing assignments")
    check = {
        "backend": req["backend"], "states": req["states"], "trace": req["trace"],
        "width": req["batch_size"], "workers": req["workers"], "dispatch": req["dispatch_ticks"],
        "campaign": record["campaign_id"], "source": record["source_revision"],
        "plan": record["plan_sha256"], "semantic": record["semantic_sha256"],
        "seconds": dict(result["seconds"], end_to_end=wall),
        "logical": result["logical_world_ticks"], "physical": result["physical_world_ticks"],
        "bytes": result["device_buffer_bytes"], "terminal": science.digest([x["digest"] for x in rows]),
        "evidence": science.digest(rows), "assigned": len(rows),
        "extinct": sum(w["alive"] == 0 for w in rows),
        **{k: sum(w[k] for w in rows) for k in ("births", "deaths", "controller_mutations", "paid")},
    }
    print(json.dumps(check, sort_keys=True), flush=True)
    return record


def diagnostic(spec):
    if not spec["trace"] or not spec["checkpoint_ticks"]:
        raise ValueError("diagnostic requires trace and at least one internal checkpoint")
    cpu = execute(dict(spec, backend="cpu"))
    gpu = execute(dict(spec, backend="cuda", workers=1))
    compare(cpu, gpu, trace=True)
    plain = dict(spec, trace=False, checkpoint_ticks=[], batch_size=3, dispatch_ticks=13)
    # Opposite comparisons also establish within-route restart equivalence
    # because the two full trajectories already agreed.
    compare(execute(dict(plain, backend="cpu", workers=2)), gpu, trace=False)
    compare(cpu, execute(dict(plain, backend="cuda", workers=1)), trace=False)
    return science.digest(cpu["result"]["worlds"])


def benchmark(base, repeats):
    times = {k: [] for k in ("cpu", "cuda")}
    digests = set()
    for _ in range(repeats):
        cpu = execute(dict(base, backend="cpu"))
        gpu = execute(dict(base, backend="cuda", workers=1))
        compare(cpu, gpu, trace=False)
        for route, receipt in (("cpu", cpu), ("cuda", gpu)):
            result = receipt["result"]
            digests.add(science.digest(result["worlds"]))
            times[route].append(result["seconds"]["execution"])
    if len(digests) != 1:
        raise ValueError("repeat drift")
    return {k: [min(v), statistics.median(v), max(v)] for k, v in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--benchmark", type=int, choices=range(1, 4))
    args = parser.parse_args()
    base = science.validate(json.loads(args.request.read_bytes()))
    if args.benchmark:
        if base["trace"]:
            parser.error("use a compact request for timing")
        result = benchmark(base, args.benchmark)
    else:
        result = diagnostic(base)
    print(json.dumps({"comparison": "exact", "result": result}))


if __name__ == "__main__":
    main()
