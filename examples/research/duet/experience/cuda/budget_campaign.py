"""Run prespecified sequential Duet panels until the next complete panel cannot fit."""

import csv
from dataclasses import asdict
from itertools import islice
import json
import math
import os
import re
import time

from engine.campaigns.artifact_lifecycle import RunStorageGuard
from engine.campaigns.report_only_closeout import closeout_report_only_run_v1

from budget_manifest import STUDIES
from five_hour import BASE, REPORTS, STUDY, command, prepare
from five_hour_analysis import result_rows
from five_hour_plan import audit, audited_keys, unused_keys
from vector4_provider import HERE, dispatch, file_hash, rehearsal_rows


def identifiers(namespace):
    # Recover the reservations for the original signed-copy study and exclude
    # public CPU records, including selected keys outside the older ledger.
    previous = audited_keys(STUDY)
    used = set().union(*previous.values(), audit.assignments())
    for path in HERE.parent.rglob("*.csv"):
        with path.open(newline="") as stream:
            rows = csv.reader(stream)
            columns = [
                i
                for i, key in enumerate(next(rows, []))
                if set(key.split("_"))
                & {"seed", "origin", "key", "field", "future", "next"}
            ]
            if columns:
                for row in rows:
                    used.update(
                        int(row[i])
                        for i in columns
                        if i < len(row) and row[i].isdigit()
                    )
    for path in HERE.parent.rglob("seeds.txt"):
        used.update(int(x) for x in path.read_text().split() if x.isdecimal())
    used.update(2251000001 + i * 15013 for i in range(100000))
    # Historical controls, original GPU namespace reserves and the rehearsal.
    for row in rehearsal_rows():
        fields = row.split()
        used.update((int(fields[0]), int(fields[4])))
    return (
        k
        for k in unused_keys(namespace, used)
        if k // 1000000 not in (2538, 2638, 2738)
    )


def make_rows(study, count, keys):
    for _ in range(count):
        seed = study.fixed_origin or next(keys)
        fields = list(islice(keys, 1 if study.fixed_origin else 4))
        for field in fields:
            for mode, law, action in study.arms:
                yield f"{seed} {mode} {law} {action} {field} 57600 14400"


def analyze(root, study, count):
    rows = result_rows(root)
    fields = 1 if study.fixed_origin else 4
    totals = [0] * len(study.arms)
    positive = negative = ties = 0
    score_sum = score_squares = 0
    for _ in range(count):
        hashes = {}
        seed = None
        values = [0] * len(totals)
        for _ in range(fields):
            field = None
            for i, arm in enumerate(study.arms):
                r = next(rows)
                if seed is None:
                    seed = r["seed"]
                if field is None:
                    field = r["field"]
                if (
                    (r["seed"], r["field"]) != (seed, field)
                    or tuple(int(r[k]) for k in ("mode", "law", "intervention")) != arm
                    or hashes.setdefault(arm[0], r["entry_hash"]) != r["entry_hash"]
                ):
                    raise ValueError("unpaired challenge branches")
                values[i] += int(int(r["active"]) > 0)
        totals = [x + y for x, y in zip(totals, values)]
        score = sum(x * w for x, w in zip(values, study.weights)) / fields
        positive += score > 0
        negative += score < 0
        ties += score == 0
        score_sum += score
        score_squares += score**2
    if next(rows, None) is not None:
        raise ValueError("extra panel rows")
    return dict(
        units=count,
        fields_per_unit=fields,
        surviving_by_arm=totals,
        positive=positive,
        negative=negative,
        ties=ties,
        score_sum=score_sum,
        score_squares=score_squares,
    )


def choose_count(remaining, rate, cap):
    # Reserve time for canonical reduction/closeout and one slow GPU chunk.
    # Fixed costs include startup checks, compilation, admission and teardown.
    available = remaining - 90 - 40
    return next(
        (
            n
            for n in (8192, 4096, 2048, 1024, 512, 256, 128, 64, 32)
            if n <= cap and n * rate * 1.25 <= available
        ),
        0,
    )


def retire(run_id, root, report, markdown, commit):
    result = closeout_report_only_run_v1(
        report_path=report,
        report_markdown=markdown,
        roots=[root],
        source_commit=commit,
        run_id=run_id,
        apply=True,
    )
    if result["status"] != "COMPLETED":
        raise RuntimeError(f"unfinished report closeout for {run_id}")


def run_budget(run_id, until):
    if not re.fullmatch(r"duet-[a-z0-9-]{1,48}", run_id):
        raise ValueError("use a fresh lowercase duet- identifier")
    if os.environ.get("CXX") != "g++-13" or command("git", "status", "--porcelain"):
        raise ValueError("require a clean checkout and CXX=g++-13")
    commit = command("git", "rev-parse", "HEAD")
    deadline = time.monotonic() + (until.timestamp() - time.time() if until else 18000)
    if deadline - time.monotonic() < 150:
        raise ValueError("insufficient time for rehearsal and closeout")
    root = BASE / run_id
    report = REPORTS / (run_id + ".md")
    if report.exists():
        raise FileExistsError(report)
    root.mkdir(mode=0o700, parents=True)
    print(
        "Budgeted campaign",
        run_id,
        commit,
        "seconds remaining",
        round(deadline - time.monotonic()),
        flush=True,
    )
    keys = identifiers(run_id)
    cursor = 0
    results = []
    rates = {}
    manifest = [asdict(study) for study in STUDIES]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    index = 0
    while True:
        start = time.monotonic()
        remaining = deadline - start
        # The fixed-history experiment runs once. Cycle through independent
        # questions with fresh paired founders. Only elapsed time changes size.
        study = STUDIES[0 if index < 2 else 1 + (index - 2) % (len(STUDIES) - 1)]
        cap = 128 if study.fixed_origin else 8192
        n = choose_count(
            remaining, rates.get(study.name, 0.3 if study.fixed_origin else 0.10), cap
        )
        if not n:
            break
        panel_id = f"{run_id}-{index:03}"
        panel = root / panel_id
        panel.mkdir()
        stage = "followup" if index else "rehearsal"
        case_keys = n * (1 if study.fixed_origin else 5) if index else 0
        rows = make_rows(study, n, keys) if index else rehearsal_rows()
        target = panel / stage
        plan = prepare(panel, stage, rows, math.floor(remaining))
        receipt = dispatch(plan, deadline, 55)
        disposition = target / "artifact_disposition_manifest.json"
        if RunStorageGuard.run_root_is_reserved(target):
            raise RuntimeError("active storage reservation after panel")
        record = dict(
            index=index,
            id=panel_id,
            source_commit=commit,
            namespace=run_id,
            key_offset=cursor,
            deadline=until.isoformat() if until else "5 hours",
            plan_sha256=plan["plan_sha256"],
            disposition_sha256=file_hash(disposition),
            evidence=receipt,
        )
        cursor += case_keys
        if index:
            record.update(experiment=asdict(study), analysis=analyze(target, study, n))
        if command("git", "rev-parse", "HEAD") != commit or command(
            "git", "status", "--porcelain"
        ):
            raise RuntimeError("source changed")
        markdown = "\n".join(
            [
                f"# Duet {study.name if index else stage}",
                "",
                "## Inputs",
                "",
                study.question
                if index
                else "Historical controls and the 512-world hardware rehearsal.",
                "",
                "## Settings",
                "",
                "W32 vector4, sm_75, development 57600 ticks, challenge 14400 ticks.",
                "",
                "## Results",
                "",
                f"{receipt['completed']} verified world assignments.",
                "```json",
                json.dumps(record, indent=2),
                "```",
                "",
                "## Limitations",
                "",
                "This engineering panel uses the native two-phase energy-only model. "
                "Fixed-lineage estimates describe one origin. Fresh cohorts average four fields per origin.",
                "",
                "## Reproduction",
                "",
                f"Use source {commit} with CXX=g++-13. "
                "For a science panel, regenerate identifiers(namespace), skip key_offset accepted keys "
                "and call make_rows with the recorded experiment and unit count. Verify the input digest. "
                "For the rehearsal regenerate rehearsal_rows().",
                "",
            ]
        )
        retire(panel_id, panel, root / (panel_id + ".md"), markdown, commit)
        elapsed = time.monotonic() - start
        if index:
            rates[study.name] = max(
                (elapsed - 15) / n, receipt["batch_seconds"] / n, 0.001
            )
        results.append(record)
        print(
            "Completed",
            panel_id,
            stage if not index else study.name,
            receipt["completed"],
            "worlds in",
            round(elapsed, 1),
            "seconds",
            flush=True,
        )
        index += 1
    lines = [
        "# Duet five-hour sequential campaign",
        "",
        "## Inputs",
        "",
        f"Source commit `{commit}`. The manifest identifies the motivating CPU studies.",
        "",
        "## Settings",
        "",
        "W32, six memory rows, development to tick 57600, challenge to tick 72000.",
        "",
        "## Results",
        "",
        "Completed panels are pooled by prespecified contrast. Approximate 95% intervals "
        "use paired independent-unit standard errors and are descriptive across this family.",
        "",
    ]
    for study in STUDIES:
        groups = [
            r["analysis"]
            for r in results
            if r.get("experiment", {}).get("name") == study.name
        ]
        n = sum(g["units"] for g in groups)
        if n:
            mean = sum(g["score_sum"] for g in groups) / n
            var = max(0, sum(g["score_squares"] for g in groups) - n * mean**2) / (
                n - 1
            )
            margin = 1.96 * math.sqrt(var / n)
            lines.append(
                f"- {study.question} Paired difference {100 * mean:.4f} percentage points "
                f"(95% interval {100 * (mean - margin):.4f} to {100 * (mean + margin):.4f}, "
                f"{n:,} {'fields' if study.fixed_origin else 'founders'})."
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "The selected copy lineage estimates generalization across food fields within that lineage. "
            "Other contrasts sample fresh paired origins and average four matched fields per origin. "
            "Every developmental extinction contributes zero to all its challenge branches. "
            "Intervals are exploratory. Each study uses independent blocks chosen only by elapsed time.",
            "Arm triples encode growth (1 copied signs, 2 fresh signs), transmission (0 whole, "
            "2 independent rows, 3 shared block, 4 inactive control), and intervention (0 intact, "
            "1 clear all marks, 2 clear third row, 3 clear other marks, 4 substitute the "
            "second balance for the third during scoring). Each contrast is the weighted sum "
            "of survival probabilities, using the ordered arms and weights in the manifest.",
            "The W32 environment uses the native energy sensor and two-phase food schedule. "
            "The CPU timing, recurrence and sensor interventions require different operators. "
            "These runs address related questions about mark withdrawal, reading use and transmission.",
            "",
            "## Reproduction",
            "",
            f"Check out {commit}. Use the approved Python environment, g++-13, CUDA sm_75, "
            "K=64, development through tick 57600 and challenge through tick 72000. "
            "Reproduce a panel with identifiers(namespace), skip key_offset accepted keys, then "
            "call make_rows with its experiment and unit count. Match the assignments SHA-256. "
            "The rehearsal uses rehearsal_rows(). Earlier private archives were outside the key audit.",
            "",
            "## Manifest and verified panels",
            "",
            "```json",
            json.dumps(dict(manifest=manifest, panels=results), indent=2),
            "```",
            "",
        ]
    )
    retire(run_id, root, report, "\n".join(lines), commit)
    print("Completed campaign", report, flush=True)
