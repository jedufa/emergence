"""One pre-budgeted D2 investigation through the normal local science front door.

An unfinished study owns a private journal outside the checkout. Repeating the same
invocation resumes its exact reservations. --audit never starts an experiment.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import threading

from engine.runtime_roots import public_runtime_path

from ..autopilot.consult import broker, contract as advice
from ..autopilot.lifetime.threshold.review import contract as desk
from ..autopilot.reliability import Journal
from ..eimf.d2 import assess
from ..eimf.records import digest, encode, integer, load, loads, require


JOURNALS = Path(public_runtime_path("duet-investigations"))


def _casebook(summary, ticks):
    winner = summary["candidate"]
    observed = (f'Origin {winner["origin"]} changed {winner["changed"]} of '
                f'{winner["decisions"]} choices under a same-input state reset.')
    counter = f'{winner["decisions"]-winner["changed"]} choices did not change. '
    counter += f'{len(summary["counterevidence"])} other assigned origins remain in the comparison.'
    proposal = dict(operation="d2_field_pair", arms=["active", "masked"], groups=1,
                    scope="same origin on a separate field", upper_ticks_per_arm=ticks,
                    question="Does UID 1 still change its winning action on another field?",
                    change="Report the first changed tick and both survival outcomes.",
                    stop="One active and one state-masked arm through the fixed horizon.")
    case = dict(id=f'd2-{winner["origin"]}', kind="history", category="History",
                title=proposal["question"], lead=observed, observed=observed, counter=counter,
                context="W32 D2. Action sensitivity alone does not establish a fitness advantage.",
                selection="Most changed actions in the assigned UID 1 histories, then lowest origin.",
                verdict="Candidate", rivals=["Field dependence", "Useful history"], proposal=proposal,
                chart=dict(type="facts", measure="Focal decisions", rows=[
                    dict(label="First changed tick", value=str(winner["first_tick"]))],
                    hint="Terminal decisions are included."), sources=[
                        dict(path="assessment", sha256=summary["assessment_sha256"])])
    book = dict(version="emergence.casebook/1", title="D2 state intervention", cohorts=[],
                cases=[case], scheduled=False, execution_authority=False)
    return dict(book=book, revision=desk.digest(book))


def _proposal(snapshot, consultation):
    case = snapshot["book"]["cases"][0]
    draft = desk.create(snapshot, case["id"], "propose", "Test the same UID on a fresh field.", groups=1)
    decision, reason = draft, "disabled"
    if consultation is not None:
        dossier = dict(contract="Return the proposed review object with only its note changed.",
                       proposal=draft, evidence=desk.brief(snapshot))
        try:
            raw, _ = broker.call(consultation, dossier, 10.0, threading.Event())
            review = advice.loads(raw)
            desk.estimate(snapshot, review)
            require(dict(review, note=draft["note"]) == draft, "different experiment")
            decision, reason = review, "accepted"
        except broker.BrokerError as exc:
            reason = exc.code
        except (ValueError, KeyError, TypeError, RecursionError, TimeoutError, OSError):
            reason = "invalid_or_unavailable"
    return dict(snapshot=snapshot, decision=decision, estimate=desk.estimate(snapshot, decision),
                consultation=reason)


def _cost(req):
    return len(req["origins"]) * len(req["arms"]) * req["total_ticks"]


def _execute(journal, stage, req, parents, experimental, audit):
    """Reserve before dispatch. A lost acknowledgement permits exact resume only."""
    from . import science
    from .capabilities import capabilities

    plan = dict(request=req, semantic_sha256=science.semantic_sha256(req),
                execution_sha256=science.execution_sha256(req))
    frozen = journal.run(stage, _cost(req), parents, "Reserve assigned world-ticks", lambda: plan)
    require(frozen == plan, "stale experiment identity")
    marker, finished = stage + "-bound", stage + "-audited"

    def bind(root):
        handle = dict(root=str(root))
        recorded = journal.run(marker, 0, [stage], "Bind attempt before dispatch", lambda: handle)
        require(recorded == handle, "attempt changed on resume")

    if finished not in journal.keys():
        require(not audit, "no audited result")
        readiness = capabilities()["routes"][req["backend"]]
        require(readiness["qualified"] is True or (
            experimental and readiness["status"] == "experimental"), "route unavailable")
        root = Path(journal.get(marker)["root"]) if marker in journal.keys() else None
        receipt = science.run(req, resume_root=root, on_start=bind)
        require(marker in journal.keys(), "missing attempt binding")
        require(receipt["ok"] is True and receipt["status"] == "COMPLETED"
                and receipt["cleanup"] == "COMPLETED", "incomplete science run: " + receipt["status"])
        for k in ("semantic_sha256", "execution_sha256"):
            require(receipt[k] == plan[k], "result identity mismatch")
        worlds = receipt["result"]["worlds"]
        result = assess(req, worlds)
        require(digest(result) == digest(receipt["assessment"]), "assessment replay mismatch")
        report = Path(receipt["report_path"]).resolve(strict=True)
        summary = dict(assessment_sha256=digest(result), report=str(report),
                       report_sha256=sha256(report.read_bytes()).hexdigest(),
                       execution_sha256=plan["execution_sha256"], route=req["backend"],
                       candidate=result["candidate"], counterevidence=result["counterevidence"],
                       outcomes=[{k: row[k] for k in ("origin", "arm", "alive", "births", "deaths",
                                                      "mutations", "digest")} for row in worlds])
        journal.run(finished, 0, [marker], "Replay and ingest native evidence", lambda: summary)

    result = journal.get(finished)
    require(result["execution_sha256"] == plan["execution_sha256"]
            and sha256(Path(result["report"]).read_bytes()).hexdigest() == result["report_sha256"],
            "sealed science report changed")
    return {k: v for k, v in result.items() if k != "report"}


def investigate(request, directory, *, backend, field, budget, experimental=False,
                consultation=None, audit=False, pause=False):
    """One deterministic, paired, same-founder follow-up. No automatic backend changes."""
    from . import science
    from .capabilities import capabilities

    req = science.validate(request)
    require(req["trace"] and "active" in req["arms"], "UID 1 active traces required")
    require(backend in ("cpu", "cuda") and type(experimental) is bool, "explicit backend required")
    integer(field, 1, 2**31-1)
    require(field != req["field"], "follow-up needs a new field")
    # Validate both request shapes before paying for the screen. The winner
    # is still unknown. No preflight here reserves a device for another route.
    science.validate(dict(req, origins=req["origins"][:1], field=field, backend=backend,
                          workers=1, arms=["active", "masked"]))
    bound = _cost(req) + 2 * req["total_ticks"]
    require(type(budget) is int and budget >= bound, "insufficient investigation budget")
    design = dict(schema="duet.d2.investigation.v1", source=science.source_sha256(),
                  request=req, backend=backend, field=field, experimental=experimental,
                  consultation_sha256=None if consultation is None else digest(consultation))
    with Journal(directory, design, budget, readonly=audit) as journal:
        summary = _execute(journal, "screen", req, [], experimental, audit)
        state = dict(screen=summary, used=journal.used, routes=capabilities()["routes"])
        keys = {"screen", "screen-bound", "screen-audited"}
        if not summary["candidate"]:
            require(not journal.pending() and set(journal.keys()) == keys, "unresolved screen journal")
            return dict(state, status="NO_CANDIDATE")
        snapshot = _casebook(summary, req["total_ticks"])
        proposal = journal.run("proposal", 0, ["screen-audited"], "Review candidate and counterevidence",
                               lambda: _proposal(snapshot, consultation))
        require(proposal["snapshot"] == snapshot and
                proposal["estimate"] == desk.estimate(snapshot, proposal["decision"]),
                "proposal audit failed")
        origin = summary["candidate"]["origin"]
        followup = science.validate(dict(req, origins=[origin], field=field, backend=backend,
                                         workers=1, arms=proposal["estimate"]["controls"]))
        require(_cost(followup) == proposal["estimate"]["challenge_tick_ceiling"], "cost mismatch")
        state.update(proposal=proposal, followup_request=followup)
        if pause:
            return dict(state, status="PROPOSED")
        result = _execute(journal, "pair", followup, ["proposal"], experimental, audit)
        keys.update(("proposal", "pair", "pair-bound", "pair-audited"))
        require(not journal.pending() and set(journal.keys()) == keys, "unresolved pair journal")
        return dict(state, status="AUDITED", used=journal.used, followup=result,
                    repeated=result["candidate"] is not None, remaining=journal.remaining)


def _report(inputs, result):
    snapshot = encode(dict(inputs=inputs, result=result)).decode()
    return (
        "# W32 D2 Investigator\n\n## Inputs\n\n"
        f"Source {inputs['revision']}. The complete request and route choices are recorded below.\n\n"
        "## Settings\n\nUID 1 from every assigned origin. Rank by changed winners on a "
        "same-input state reset, breaking ties by lowest origin. One active and one "
        "masked arm on a fresh field for the strongest nonzero contrast.\n\n"
        "## Results\n\n"
        f"{result['status']}. Used {result['used']} assigned world-ticks.\n\n"
        f"```json\n{snapshot}\n```\n\n"
        "## Limitations\n\nA post-selected, same-founder action comparison. "
        "No inference of improved fitness, general learning or Qualification.\n\n"
        "## Reproduction\n\nSave inputs.request as request.json at the listed revision. "
        "Use a fresh investigation ID and the same route, field, budget and admission settings.\n\n"
        "`./tools/bin/emergence-python -m examples.research.duet.shared.investigate "
        f"request.json d2-NEW --backend {inputs['backend']} --field {inputs['field']} "
        f"--budget {inputs['budget']}" + (" --experimental" if inputs["experimental"] else "")
        + "`\n"
    )


def mission(study_id, *, pause=False, audit=False, **options):
    """CLI owner of an exact journal root. Retire only after full read-only audit."""
    from engine.campaigns.report_only_closeout import (
        closeout_report_only_run_v1, read_report_markdown_v1,
    )
    from . import science

    require(re.fullmatch(r"d2-[A-Za-z0-9_-]{1,60}", study_id), "invalid investigation ID")
    directory = JOURNALS / study_id
    report = directory.with_suffix(".md")
    require(directory.resolve() == directory and not directory.is_symlink(), "invalid journal path")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=science.REPO, text=True).strip()
    inputs = dict(options, revision=revision, source=science.source_sha256(), study=study_id)
    if report.exists():
        body = read_report_markdown_v1(report)
        saved = loads(body.split("\n```json\n", 1)[1].split("\n```", 1)[0])
        require(digest(saved["inputs"]) == digest(inputs), "stale investigation")
        result = saved["result"]
        require(body == _report(inputs, result), "report changed")
        if report.read_text(encoding="utf-8") != body:
            require(not directory.exists(), "completed journal reappeared")
            return dict(result, cleanup="COMPLETED")
        require(not audit, "cleanup pending")
        if directory.exists():
            require(result == investigate(directory=directory, audit=True, **options),
                    "journal differs from report")
        else:
            require((report.parent / f".{report.name}.closeout").is_dir(), "missing transaction")
    else:
        result = investigate(directory=directory, audit=audit, pause=pause, **options)
        if audit or result["status"] == "PROPOSED":
            return dict(result, cleanup="PRESERVED")
        require(investigate(directory=directory, audit=True, **options) == result, "audit mismatch")
        body = _report(inputs, result)
    closed = closeout_report_only_run_v1(
        report_path=report, report_markdown=body, roots=[directory],
        source_commit=revision, run_id=study_id, apply=True)
    return dict(result, cleanup=closed["status"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("study_id", help="Fresh d2-<id> or the exact ID to resume")
    parser.add_argument("--backend", required=True, choices=["cpu", "cuda"], help="Follow-up route")
    parser.add_argument("--field", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True, help="Total assigned world-ticks")
    for flag in ("experimental", "pause", "audit"):
        parser.add_argument("--" + flag, action="store_true")
    args = vars(parser.parse_args())
    args["request"] = load(args["request"])
    print(encode(mission(**args)).decode())


if __name__ == "__main__":
    main()
