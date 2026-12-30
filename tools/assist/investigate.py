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


def prepare_birth(*, stage=False):
    """Check the pinned investigator copy. Only a requested CPU run may create it."""
    from examples.research.duet.autopilot import prepare
    path = AUTOPILOT/"baseline/native"
    instruction = "Run python3 -BS examples/research/duet/autopilot/prepare.py from the repository root."
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("invalid native staging directory")
    if not path.is_dir() and not stage:
        raise ValueError("Birth evidence requires the pinned CPU inputs. "+instruction)
    if stage:
        proc = subprocess.run([sys.executable,"-BS","prepare.py"],cwd=AUTOPILOT,
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
        if proc.returncode:
            raise ValueError("CPU staging failed. "+instruction)
    records = json.loads((AUTOPILOT/"native.json").read_bytes())
    prepare.verify(path,records,1)
    if {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()} != set(records):
        raise ValueError("unexpected staged CPU sources. Check the original pinned checkout")


def _native(*argv):
    # No shell, provider, or executable supplied by a study.
    prepare_birth()
    proc = subprocess.run([sys.executable, "-BS", *map(str, argv)], cwd=AUTOPILOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        # A native parser error can include transcript or evidence contents.
        raise ValueError(f"native investigator failed ({proc.returncode}). Inspect the evidence locally.")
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
        prepare_birth(stage=True)
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        _native("pilot.py", *command, *jobs)
    elif args.resume:
        prepare_birth(stage=True)
        _native("pilot.py", "resume", root, *jobs)
    paths = _native("-m", "inquiry.paths", root, *jobs)
    return birth_summary(root, paths, args.case, args.full)


def opportunities(folder, result):
    """Descriptive D3 counts over all assignments, including histories without births."""
    from examples.research.duet.experience.duplication.delay.matched import study
    path = folder/"main.csv"
    rows = study.checked_table(path, study.assignments())
    if study.digest(path) != result["sha256"]["main.csv"]:
        raise ValueError("matched rows changed after audit")
    groups = {}
    for sensor in study.SENSORS:
        for arm in study.a.ARMS:
            selected = [r for r in rows if r["sensor"]==sensor and r["arm"]==arm]
            totals = {k:sum(r[k] for r in selected) for k in (
                "ticks","births","decisions","paid","extra",*study.a.EVENTS,
                "samples","changed","timing","both")}
            positive = {k:sum(bool(r[k]) for r in selected) for k in (
                "opportunities","edits","expressed","samples","changed","timing",
                "responsive","active","normal_active")}
            groups[sensor+"_"+arm] = dict(assigned=len(selected), totals=totals, positive_histories=positive)
    return dict(ok=True, backend="cpu", study="matched", main_sha256=result["sha256"]["main.csv"],
                groups=groups,
                scope="Descriptive after the registered panel. Totals count events in development. "
                      "Positive histories count at least one event, with responsive and active at entry "
                      "and normal_active at intact challenge end. Events and branches share founders.")


def delay(args):
    from examples.research.duet.experience.duplication.delay.matched import audit
    result = audit.verify(args.root or audit.DATA)
    if args.opportunities:
        return opportunities(args.root or audit.DATA, result)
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
    from examples.research.duet.experience.duplication.delay.matched.switch import audit as switch
    audit = {"balance":balance, "readings":readings, "switch":switch}[args.study]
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
    elif audit is switch:
        output.update(founders=len(report["founders"]),histories=report["histories"],branches=report["branches"],
                      outcomes={arm:{field:{key:value for key,value in row.items() if not key.endswith("_ticks")}
                                     for field,row in fields.items()} for arm,fields in report["outcomes"].items()},
                      scope="Selected paired founders. Switch new observations at challenge entry. "
                            "Intake loses the signal and silent gains it. Use --full for durations.")
    else:
        output.update(branches=report["branches"],cases=report["cases"])
    return output


def signal(args):
    """Report the single preregistered signal contrast with its uncertainty."""
    from examples.research.duet.experience.duplication.delay.matched.signal import audit
    result = audit.verify(args.root or audit.DATA)
    if args.full:
        return dict(ok=True,backend="cpu",**result)
    return dict(ok=True,backend="cpu",registration=result["registration"],primary=result["primary"],
                assigned=result["assigned"],alternate_rows=result["alternate_rows"],
                arms={k:{field:v[field] for field in ("entered","early_losses","survived","novel","both_fields",
                                                       "cut","both_flat_losses","exceptions")}
                      for k,v in result["arms"].items()},
                pairs_sha256=result["sha256"]["pairs.csv"],scope=result["scope"]+
                " Both arms keep mutable receptor sites. Silent receives a zero reading.")


def routes(args):
    """Distinguish a measured entry effect from the later survival prediction."""
    from examples.research.duet.experience.duplication.delay.matched.routes import audit, forecast
    module = forecast if args.study == "forecast" else audit
    result, rows = module.verify(args.root or module.DATA)
    if args.full:
        return dict(ok=True,backend="cpu",**result,rows=rows)
    if module is forecast:
        # Keep every counterexample to the proposed rule. The two comparisons'
        # full error lists remain in the detailed report.
        for rule in ("both_rule","always_loss"):
            for name in ("misses","false_alarms"):
                del result["comparisons"][rule][name]
        result["scope"] += " Use --full for comparison error lists and all assignments."
    else:
        result["definitions"] = ("usual and flat count agents with a nonzero response to replacing "
                                 "harvest 3 or balance 4. Both counts their intersection. Same requires "
                                 "equal relative score changes. Responsive uses a synthetic impulse.")
    return dict(ok=True,backend="cpu",**result)


def archive(args):
    """Check all vector4 reference rows against the pinned legacy CPU sources."""
    from examples.research.duet.experience.cuda import archive_test as oracle, backend
    path = Path(oracle.__file__).with_name("archive.json")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "ea0b32521ba26b0ef24a8352bcf31a1e7cbf78a1a53d60a46f00aa4f7d43695e":
        raise ValueError("review the changed reference archive")
    reference = json.loads(data)
    expected = [*oracle.duplication(), *oracle.linkage()]
    cases = [" ".join(map(str,case)) for case,_ in expected]
    if (len(cases) != len(set(cases)) or len(cases) != 18
            or reference["total"] != reference["passed"] or reference["total"] != len(cases)
            or reference["archive_sha256"] != oracle.ARCHIVE or reference["input_columns"] != backend.INPUT
            or oracle.COLUMNS != backend.COLUMNS
            or reference["harness_sha256"] != hashlib.sha256(Path(oracle.__file__).read_bytes()).hexdigest()):
        raise ValueError("unexpected archive source, controls or schema")
    lines, checks, frame_only = [], 0, 0
    for (case, historical), record in zip(expected,reference["results"],strict=True):
        line = record["row"].encode("ascii")
        if (not record["passed"] or record["differences"] or list(case) != record["case"]
                or hashlib.sha256(line).hexdigest() != record["row_sha256"]):
            raise ValueError("changed historical row")
        values = dict(zip(oracle.COLUMNS,map(int,line.split(b" ")),strict=True))
        values.update({k:record[k] for k in ("entry_sha256","end_sha256")})
        fields = {**historical,**dict(zip(backend.INPUT,case,strict=True))}
        # The archive has the full endpoint digest, not a separate digest
        # of its native prefix. Only an actual host replay can recompute it.
        frame_only += "end_native_sha256" in fields
        if (record["checks"]!=len(fields) or record["active"]!=values["active"]
                or any(values[k]!=v for k,v in fields.items() if k!="end_native_sha256")):
            raise ValueError("historical fields disagree with independent source tables")
        checks += len(fields)
        lines.append(line.replace(b" ",b",")+b"\n")
    payload = backend.HEADER+b"".join(lines)
    backend.validate(cases,payload)
    result = dict(ok=True, reference="archived CPU controls for vector4", cases=len(cases),
                  founders=len({case[0] for case,_ in expected}), columns=len(backend.COLUMNS),
                  source_checks=checks-frame_only, native_prefix_checks_requiring_replay=frame_only,
                  world_ticks=backend.world_ticks(payload), archive_sha256=digest,
                  ordered_csv_sha256=hashlib.sha256(payload).hexdigest(),
                  comparison="none", scope="Engineering controls selected after outcomes. Offline identity and "
                  "accounting only. No CPU or GPU execution, device admission or treatment estimate.")
    if args.results:
        from .diagnose import _regular
        with _regular(args.results) as stream:
            actual = stream.read(len(backend.HEADER)+1024*len(cases)+1)
        backend.validate(cases,actual)
        result["ok"] = actual == payload
        result["comparison"] = "exact" if result["ok"] else "different"
        result["supplied_sha256"] = hashlib.sha256(actual).hexdigest()
        if not result["ok"]:
            result["mismatched_rows"] = [i for i,(before,after) in
                 enumerate(zip(payload.splitlines()[1:],actual.splitlines()[1:],strict=True),1) if before!=after]
    if args.full:
        result.update(counters=reference["results"])
    return result


def register(subparsers):
    from . import inheritance, lifetime, reversal
    p = subparsers.add_parser("investigate", help="audit evidence or explicitly run CPU investigations")
    modes = p.add_subparsers(dest="study", required=True)
    from examples.research.duet.eimf import retrospect
    retrospect.configure(modes.add_parser("retrospect", help="reconstruct historical EIMF rules on CPU"))
    lifetime.register(modes)
    reversal.register(modes)
    inheritance.register(modes)
    for study, help_text in (("routes","audit the stored entry-score contrasts"),
                             ("forecast","audit the separate prediction on fresh intake founders")):
        r = modes.add_parser(study,help=help_text)
        r.add_argument("root",type=Path,nargs="?",help="defaults to the public entry study")
        r.set_defaults(handler=routes)
    c = modes.add_parser("archive", help="audit archived vector4 reference rows without using a GPU")
    c.add_argument("--results", type=Path, help="optionally compare an ordered 18-row endpoint CSV")
    c.set_defaults(handler=archive)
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
    d.add_argument("--opportunities", action="store_true", help="audit and count developmental timing opportunities")
    d.set_defaults(handler=delay)
    s = modes.add_parser("signal",help="verify the fixed-architecture receptor comparison")
    s.add_argument("root",type=Path,nargs="?",help="defaults to the public signal study")
    s.set_defaults(handler=signal)
    for name in ("readings","balance","switch"):
        p = modes.add_parser(name, help="audit the exploratory "+name+" challenges on both CPU builds")
        p.add_argument("root", type=Path, nargs="?", help="defaults to the public results")
        p.set_defaults(handler=probes)
