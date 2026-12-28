"""Run a registered CPU investigation or audit one before briefing an agent."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from . import ROOT

AUTOPILOT = ROOT / "examples/research/duet/autopilot"
SCREEN = ("sham", "extra", "cancel", "reserve", "escrow", "refund")


def _native(*argv):
    # No shell, provider, or executable supplied by a study.
    proc = subprocess.run([sys.executable, "-BS", *map(str, argv)], cwd=AUTOPILOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        last = proc.stderr.decode(errors="replace").strip().splitlines()[-1:]
        raise ValueError(f"native investigator failed ({proc.returncode}). Inspect local evidence. {last}")
    return json.loads(proc.stdout)


def _case(case, path):
    event, ends, repeats = case["event"], case["ends"], case["repeats"]
    out = dict(seed=case["seed"], child=event["uid"], parents=[event["a"], event["b"]],
               tick=event["tick"], classification=case["classification"],
               endpoints={k: ends[k] for k in SCREEN if k in ends}, source=case["ref"])
    if case["hit"]:
        intact = [r for r in repeats if r["ends"]["sham"]]
        out.update(headline=case["headline"], question=case["next"], limits=case["limits"],
                   fields=dict(tested=len(repeats), intact_alive=len(intact),
                               all_six_match=sum(r["match"] for r in repeats),
                               reserve_extinct_when_intact_alive=sum(not r["ends"]["reserve"] for r in intact)))
        if path["exclusions"]:
            out["exclusions"] = []
            for row in path["exclusions"]:
                eligible = [r for r in row["repeats"] if r["end_intact"] and not r["end_base"]]
                out["exclusions"].append(dict(
                    branch=row["base"], parent=row["parent"], tick=row["excluded_tick"],
                    control_tick=row["adjacent_tick"], baseline=row["end_base"],
                    control=row["end_adjacent"], edited=row["end_edited"],
                    fields_tested=len(row["repeats"]), eligible=len(eligible),
                    restored=sum(bool(r["end_edited"]) for r in eligible)))
        readings = [cell for pair in path["readings"] for cell in pair["comparisons"]]
        if readings:
            out["stored_readings"] = dict(tested=len(readings),
                switched=sum(bool(r["end"]) != bool(r["changed_end"]) for r in readings))
    return out


def birth_summary(root, paths, selected=None, full=False):
    data = (root/"report.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != paths["report_sha256"]:
        raise ValueError("report changed after native audit")
    report = json.loads(data)
    cases = report["cases"]
    def key(c):
        return c["seed"], c["event"]["uid"]
    details = {(p["seed"],p["uid"]): p for p in paths["cases"]}
    if (len(details) != len(paths["cases"]) or len(set(map(key,cases))) != len(cases)
            or set(details) != {key(c) for c in cases if c["hit"]}):
        raise ValueError("case membership differs from audited paths")
    hits = [c for c in cases if c["hit"]]
    show = cases if full else (hits or cases)[:1]
    if selected:
        show = [c for c in cases if key(c) == tuple(selected)]
        if not show:
            raise ValueError("unknown seed and child in this audited study")
    response = dict(ok=True, backend="cpu", historical=report["historical"],
                    report_sha256=paths["report_sha256"], summary=report["summary"],
                    classes=Counter(c["classification"] for c in cases),
                    further_cases=len(cases)-len(show),
                    other_hits=[key(c) for c in hits if c not in show][:8],
                    cases=[dict(c, path=details.get(key(c))) if full else _case(c, details.get(key(c)))
                           for c in show],
                    scope="Native audit passed. Selected births and fields share founders. "
                          "Numbering, costs and partner changes can alter survival. Inspect report.json for limits.")
    return response


def birth(args):
    root = args.root.resolve()
    if not (AUTOPILOT/"pilot.py").is_file():
        raise ValueError("use a complete Emergence source checkout for the CPU investigator")
    if root.is_relative_to(ROOT):
        raise ValueError("use a private campaign root outside the checkout")
    if args.from_survey:
        if args.index is None or args.limit is None:
            raise ValueError("from-survey needs a field --index and follow-up --limit")
    elif args.index is not None or args.limit is not None:
        raise ValueError("--index and --limit apply only to --from-survey")
    jobs = ["--jobs", args.jobs]
    if args.replay or args.from_survey:
        if root.exists():
            raise ValueError("use a new root, or --resume a saved study")
        if args.replay:
            # One selected historical origin, its original field block and no other work.
            command = ["start", root, "--first", 3065, "--starts", 1, "--index", 11, "--limit", 1]
        else:
            command = ["from-survey", root, "--survey", args.from_survey.resolve(strict=True),
                       "--index", args.index, "--limit", args.limit]
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        _native("pilot.py", *command, *jobs)
    elif args.resume:
        _native("pilot.py", "resume", root, *jobs)
    paths = _native("-m", "inquiry.paths", root, *jobs)
    return birth_summary(root, paths, args.case, args.full)


def delay(args):
    from examples.research.duet.experience.duplication.delay.matched import audit
    result = audit.verify(args.root or audit.DATA)
    if args.full:
        return dict(ok=True, backend="cpu", **result)
    return dict(ok=True, backend="cpu", registration=result["registration"],
                assigned=result["assigned"], founders=result["founders"],
                alternate_rows=result["alternate_rows"], world_ticks=result["world_ticks"],
                no_edit_triads=result["no_edit_triads"],
                groups={group: {k: row[k] for k in ("entered", "early_losses", "survived", "novel", "cut", "both_fields",
                                                    "both_flat_losses", "exceptions")}
                        for group, row in result["groups"].items()},
                tests={name: {k: row[k] for k in ("positive", "negative", "tied", "difference_pp",
                                                  "p", "adjusted", "passed", "histogram")
                              if k != "histogram" or name.startswith("interaction")}
                       for name, row in result["tests"].items()},
                pairs_sha256=result["sha256"]["pairs.csv"],
                scope=result["scope"]+" Failure to reject does not establish equivalence.")


def probes(args):
    from examples.research.duet.experience.duplication.delay.matched.balance import audit as balance
    from examples.research.duet.experience.duplication.delay.matched.readings import audit as readings
    audit = readings if args.study == "readings" else balance
    report = audit.verify(args.root or audit.DATA)
    if args.full:
        return dict(ok=True,backend="cpu",**report)
    output = dict(ok=True,backend="cpu",registration=report["registration"],
                  main_sha256=report["sha256"]["main.csv"], scope=report["scope"])
    if audit is readings:
        output["order"] = "Original, alternate, both. Each gives survivors, losses and rescues."
        for group in ("matched","focal","earlier"):
            source = report[group]
            output[group] = dict(cases=source["cases"], outcomes={
                name:[[data[side][k] for k in ("survived","lost","rescued")] for side in readings.ENDS]
                for name,data in source["outcomes"].items()})
    else:
        output.update(branches=report["branches"],cases=report["cases"])
    return output


def register(subparsers):
    p = subparsers.add_parser("investigate", help="audit a CPU investigation or explicitly run birth follow-ups")
    modes = p.add_subparsers(dest="study", required=True)
    b = modes.add_parser("birth", help="audit existing investigator output, with optional CPU execution")
    b.add_argument("root", type=Path)
    start = b.add_mutually_exclusive_group()
    start.add_argument("--replay", action="store_true", help="run historical founder 2297014846 on CPU")
    start.add_argument("--from-survey", type=Path, help="audit and extend an existing prospect survey")
    start.add_argument("--resume", action="store_true", help="resume CPU work with the frozen plan")
    b.add_argument("--index", type=int, choices=range(1000), metavar="N")
    b.add_argument("--limit", type=int, choices=range(1,257), metavar="N")
    b.add_argument("--jobs", type=int, default=1, choices=range(1,17))
    b.add_argument("--case", type=int, nargs=2, metavar=("SEED", "CHILD"))
    b.set_defaults(handler=birth)
    d = modes.add_parser("delay", help="verify the matched panel and report all six tests")
    d.add_argument("root", type=Path, nargs="?", help="defaults to the public matched results")
    d.set_defaults(handler=delay)
    for name in ("readings","balance"):
        p = modes.add_parser(name, help="audit the exploratory "+name+" challenges on both CPU builds")
        p.add_argument("root", type=Path, nargs="?", help="defaults to the public results")
        p.set_defaults(handler=probes)
