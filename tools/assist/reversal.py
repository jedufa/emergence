"""Read-only briefing for the frozen Duet CPU reversal census and held-out controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from . import ROOT, encode
from .diagnose import _regular

PILOT = Path("examples/research/duet/autopilot")
STUDY = Path("lifetime/reversal")
FAMILIES = ("level", "order")
BUILDS = ("main", "alt")

# Bind the 07a1ba4 study and 6c56776 feasibility proof even in source archives without Git metadata.
# Adding a later experiment or a new interpretation must not change this inventory.
FILES = (
    "PLAN.md", "CALIBRATION.md", "PAIRED_PLAN.md", "REPEAT_PLAN.md",
    "__init__.py", "actor.cpp", "census.py", "native.py", "protocol.py",
    "controls.py", "paired.py", "repeat.py", "study.py",
    "data/summary.json", "data/held-out.json", "data/paired-held-out.json",
    "data/repeat-held-out.json", "bounds.py", "data/bounds.json", "mechanism.py", "data/mechanism.json",
    *(f"data/{prefix}{build}.sources" for build in BUILDS for prefix in ("", "actor-")),
    *(f"{family}/{file}" for family in FAMILIES for file in ("spec.json", "manifest.json", "assignments.csv")),
    *(f"data/{build}-{family}.sha256" for family in FAMILIES for build in BUILDS),
    *(f"data/{file}.jsonl" for f in FAMILIES for file in (f, f + "-assay", "repeat-" + f)),
)
PIN = "51c05d0f945a4b7f0771748bd0192e3a39d51b3929f26e0ee71bcbbcb3bd9443"


def check(ok, label):
    if not ok:
        raise ValueError(f"reversal audit: {label}")


def digest(blob):
    return sha256(blob).hexdigest()


def read(path, limit=2**21):
    check(path.resolve() == path, f"nonlocal file {path.name}")
    with _regular(path) as stream:
        raw = stream.read(limit + 1)
    check(len(raw) <= limit, f"oversized file {path.name}")
    return raw


def bundle(root):
    """Match both inventories before importing the reader or using its records."""
    manifest = json.loads(read(root / "SOURCE_MANIFEST.json", 2**24))
    records = {r["path"]: r for r in manifest["files"]}
    check(len(records) == len(manifest["files"]), "duplicate source manifest path")

    def verified(relative):
        record = records.get(relative.as_posix())
        check(record, f"missing source manifest entry {relative.name}")
        raw = read(root / relative)
        check(len(raw) == record["bytes"] and digest(raw) == record["sha256"],
              f"source manifest mismatch {relative.name}")
        return raw

    entries = [line.split("  ", 1) for line in verified(PILOT / "RELEASE.sha256").decode().splitlines()]
    release = {path: value for value, path in entries}
    check(len(entries) == len(release), "duplicate Autopilot release path")
    data = {}
    for name in FILES:
        path = STUDY / name
        raw = verified(PILOT / path)
        check(release.get(path.as_posix()) == digest(raw), f"Autopilot release mismatch {name}")
        data[name] = raw
    # The per-study pin is independent of changes elsewhere in either inventory.
    hashes = {name: digest(raw) for name, raw in data.items()}
    check(digest(encode(hashes).encode()) == PIN, "frozen study changed")
    return data


def lines(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    check("".join(encode(r) + "\n" for r in rows).encode() == raw, "noncanonical evidence")
    return rows


def validate_case(study, family, origin, assay, key):
    """Recount the behavior on file. Hidden-state replay requires --replay."""
    cap = origin["capture"]
    status = "tested" if cap else "ineligible" if origin["sample_active"] else "lost"
    check(origin["seed"] == key == assay["seed"] and assay["status"] == status
          and assay["uid"] == (int(cap["agent"]) if cap else None)
          and 0 <= origin["eligible"] == len(origin["roster"]) <= origin["sample_active"] <= 512
          and bool(cap) == bool(origin["eligible"])
          and (origin["ticks"] > study.census.late.SAMPLE) == bool(origin["sample_active"])
          and (origin["ticks"] == 57600 or not origin["end_active"])
          and digest(study.emit(origin)) == assay["census_sha256"], f"unmatched origin {key}")
    if not cap:
        check(assay["screen"] is False and "branches" not in assay, "unassessed origin counted")
        return

    chosen = min(origin["roster"], key=lambda item: (item[3], item[0]))
    check(chosen[:3] == [assay["uid"], assay["slot"], assay["age"]]
          and assay["eligible"] == origin["eligible"]
          and all(assay[k] == int(cap[k]) for k in ("slot", "site", "age", "width")), "snapshot identity")
    q = study.protocol
    plan = q.schedule(key, family)
    branches = assay["branches"]
    check(encode(vars(plan)) == encode(assay["schedule"])
          and set(branches) == set(study.BRANCHES) and len(assay["probes"]) == 2,
          f"incomplete assignment {key}")
    check(assay["bounds"] == study.native.Model(cap).ceiling(), f"motor ceiling {key}")
    values = {"-": q.LOW, ".": q.NEUTRAL, "+": q.HIGH}
    original = []
    for name in study.BRANCHES:
        row = branches[name]
        check(len(row["actions"]) == 64 and set(row["actions"]) <= set("0123456"), "choice coverage")
        events = [SimpleNamespace(choice=int(a), feedback=values[v])
                  for a, v in zip(row["actions"], row["feedback"], strict=True)]
        if name == "informative":
            original = events
        override = q.yoke(plan, name, original)
        expected = override or [q.earned(e.choice, plan.target(cue, i, name))
                                for i, (e, cue) in enumerate(zip(events, plan.cues, strict=True))]
        check(expected == [e.feedback for e in events] and row == q.measure(plan, events, name),
              f"choice or feedback discrepancy {key} {name}")
    check(branches["sham"] == branches["informative"], "sham trajectory")
    for index, gap in zip(q.GAP_AFTER, assay["probes"], strict=True):
        check(all(len(s) == 4 and set(s) <= set("0123456") for s in gap["actions"]), "probe actions")
        left, right, _ = gap["actions"]
        paired = list(zip(left, right, strict=True))
        hits = sum(int(a) == plan.target(i, index, "informative")
                   and int(b) == plan.target(i, index, "opposite") for i, (a, b) in enumerate(paired))
        changes = sum(a != b for a, b in paired)
        check(hits == gap["both_correct"] and changes == gap["switches"]
              and changes <= gap["scores"] <= gap["hidden"] <= 4, "gap verdict")
    # Compare against every archived shortcut. --replay also reruns the policies.
    rivals = assay["rivals"]
    check(set(rivals) == set(study.controls.SHORTCUTS)
          and assay["margins"] == q.margins(branches, [dict(post=v) for v in rivals.values()])
          and assay["screen"] == q.screen(branches, assay["probes"]), f"screen or margins {key}")


def family_report(study, data, family, keys, selected, full):
    raw = data[f"data/{family}.jsonl"]
    trials = data[f"data/{family}-assay.jsonl"]
    for build in BUILDS:
        check(data[f"data/{build}-{family}.sha256"] == f"{digest(raw)}  {family}.jsonl\n".encode(),
              f"{build} census receipt {family}")
    origins, assays = lines(raw), lines(trials)
    case = None
    for line, (key, origin, result) in enumerate(zip(keys, origins, assays, strict=True), 1):
        validate_case(study, family, origin, result, key)
        if key == selected:
            case = describe_case(family, line, origin, result, full)
    report = study.report(origins, assays)
    report.update(census_sha256=digest(raw), assay_sha256=digest(trials))
    tested = [r for r in assays if r["status"] == "tested"]
    extra = dict(
        switch_seeds=[r["seed"] for r in tested if any(p["switches"] for p in r["probes"])],
        margins_met={k: sum(min(r["margins"]["deltas"][k]) >= 2 for r in tested)
                     for k in ("noise", "shuffled", "shortcut")},
        all_margins_and_net=sum(r["margins"]["passes"] for r in tested))
    keep = ("assigned", "lost", "ineligible", "failed", "tested", "nonempty", "bounds",
            "variable_choices", "gaps", "flags", "pass_with_margins")
    brief = {k: report[k] for k in keep}
    info = report["branches"]["informative"]
    brief["informative"] = {k: info[k] for k in ("post", "last", "choices", "misses", "net")}
    brief["informative"]["window_n"] = 16 * len(tested)
    return report, {**(report if full else brief), **extra}, case


def describe_case(family, line, origin, result, full):
    folder = (PILOT / STUDY / "data").as_posix()
    case = dict(family=family, seed=result["seed"], uid=result["uid"], status=result["status"],
                ticks=origin["ticks"], eligible=origin["eligible"],
                sources=[f"{folder}/{family}{suffix}.jsonl:{line}" for suffix in ("", "-assay")])
    if full:
        return dict(case, assay=result, capture=origin["capture"])
    if result["status"] == "tested":
        case.update({k: result[k] for k in ("age", "site", "width", "bounds", "probes", "screen", "margins")})
        case.update(changes=result["schedule"]["changes"], gaps=result["schedule"]["gaps"],
                    probe_action_order=["informative", "opposite", "zeroed"],
                    post={name: row["post"] for name, row in result["branches"].items()})
        info = result["branches"]["informative"]
        case["informative"] = {k: info[k] for k in ("first", "last", "misses", "net", "latency")}
    return case


def check_panels(data, family, repeat, report):
    raw = data[f"data/repeat-{family}.jsonl"]
    panels = lines(raw)
    start, n = repeat.PANELS["held-out"]
    check(len(panels) == n and digest(raw) == report["panels_sha256"], "repeated panel receipt")
    for i, panel in enumerate(panels):
        check(panel["family"] == family and panel["start"] == start + repeat.SIZE * i
              and set(panel["results"]) == set(repeat.paired.KINDS), "repeated panel coverage")
        for score in panel["results"].values():
            passed = score["screen_count"] >= 6 and all(min(v) >= 26 for v in score["margins"].values())
            check(score["passed"] == passed, "repeated panel decision")
    for name, row in report["counts"].items():
        cases = [panel["results"][name] for panel in panels]
        check(row["coverage"] == len(cases) and row["flags"] == sum(c["passed"] for c in cases)
              and row["first"] == sum(c["first"] for c in cases), "repeated panel totals")


def calibration(data, full):
    from examples.research.duet.autopilot.lifetime.reversal import repeat
    paired = repeat.paired
    controls = paired.controls
    single, pair, multi = [json.loads(data[f"data/{prefix}held-out.json"])
                           for prefix in ("", "paired-", "repeat-")]
    check(all(r["split"] == "held-out" and set(r["families"]) == set(FAMILIES)
              for r in (single, pair, multi))
          and single["start"] == controls.SETS["held-out"][0] and pair["start"] == paired.SETS["held-out"][0]
          and single["n_per_strategy"] == pair["n_per_family"] == multi["panels_per_family"] == 100
          and multi["schedules_per_panel"] == repeat.SIZE == 8, "calibration design")
    output = dict(complete_per_policy=100, columns=[*controls.POSITIVE, "max_negative"])
    for family in FAMILIES:
        a = single["families"][family]["counts"]
        b = pair["families"][family]["rows"]
        c = multi["families"][family]["counts"]
        check_panels(data, family, repeat, multi["families"][family])
        for rows, names, count in ((a, controls.KINDS, "covered"), (b, paired.KINDS, "coverage"),
                                   (c, paired.KINDS, "coverage")):
            check(set(rows) == set(names) and all(row[count] == 100 for row in rows.values()),
                  "calibration coverage")

        def detections(rows, key="flags"):
            return [*(rows[name][key] for name in controls.POSITIVE),
                    max(row[key] for name, row in rows.items() if name not in controls.POSITIVE)]

        outcomes = dict(screen=detections(a), screen_and_margins=detections(a, "flags_with_margins"),
                        paired=detections(b), repeat_first=detections(c, "first"),
                        repeat_eight=detections(c))
        outcomes["targets_met"] = [name for name, (one, inference, worst) in outcomes.items()
                                   if min(one, inference) >= 90 and worst <= 5]
        output[family] = outcomes
    if full:
        output["reports"] = dict(single=single, paired=pair, repeated=multi)
    return output


def investigate(args):
    data = bundle(ROOT)
    from examples.research.duet.autopilot.lifetime.reversal import study
    groups = study.census.assignments()
    check(args.case is None or any(args.case in keys for keys in groups.values()), "unknown origin seed")
    summary = json.loads(data["data/summary.json"])
    check(summary["version"] == 1 and summary["builds"] == list(BUILDS)
          and set(summary["families"]) == set(groups) == set(FAMILIES), "study design")
    families, case = {}, None
    for family, keys in groups.items():
        report, brief, match = family_report(study, data, family, keys, args.case, args.full)
        check(encode(report) == encode(summary["families"][family]), f"raw totals differ for {family}")
        families[family] = brief
        case = match or case
    controls = calibration(data, args.full)
    from examples.research.duet.autopilot.lifetime.reversal import bounds
    exclusions = json.loads(data["data/bounds.json"])
    check(encode(exclusions) == encode(bounds.report()), "gap feasibility drift")
    for family, certificate in exclusions["families"].items():
        families[family]["excluded"] = {k: certificate[k] for k in ("structural", "cue", "scalar")}
        check(certificate["unresolved"] == 0 and
              sum(families[family]["excluded"].values()) == families[family]["tested"], "incomplete ceiling")
        if case and case["family"] == family and case["status"] == "tested":
            reviewed = next((r for r in certificate["reviewed"] if r["seed"] == case["seed"]), None)
            case["exclusion"] = reviewed["status"] if reviewed else "structural"
            if reviewed and "certificate" in reviewed:
                case["scalar_certificate"] = reviewed["certificate"]
    if args.replay:
        report = study.verify(ROOT / PILOT / STUDY / "data")
        check(encode(report) == encode(summary) and bundle(ROOT) == data, "native replay drift")

    result = dict(ok=True, backend="cpu", study="reversal-v1",
                  verification="archived receipts and recount" + (" + native assay replay" if args.replay else ""),
                  summary_sha256=digest(data["data/summary.json"]),
                  scope="Detached fixed scores and proxy net. All 128 snapshots were unable to pass the gap screen. "
                        "A history-dependent choice alone cannot show learning. Losses have unknown ability. "
                        "Calibration uses separate software controls. Eight pairs test repeatability only.")
    if case:
        result["case"] = case
    if not case or args.full:
        result.update(families=families, calibration=controls)
    if args.full:
        result["receipts"] = {k: v for k, v in summary.items() if k != "families"}
    return result


def register(modes):
    cmd = modes.add_parser("reversal", help="check the CPU lifetime reversal study and synthetic controls")
    cmd.add_argument("--case", type=int, metavar="SEED", help="brief one assigned origin, including losses")
    cmd.add_argument("--replay", action="store_true", help="also rerun both native scoring builds from census")
    cmd.add_argument("--full", action="store_true", default=argparse.SUPPRESS,
                     help="include all branch totals and held-out control reports")
    cmd.set_defaults(handler=investigate)
