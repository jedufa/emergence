"""One source-bound lifetime case. The offline reducer never builds or runs a world."""
from hashlib import sha256

from ....eimf import realized
from ....eimf.records import encode, integer, loads, record, require, seal, unseal
from . import archive, findings, native, protocol, review, scoring


def _sha(data):
    return sha256(data).hexdigest()


def _file(kind, payload):
    return encode(seal("lifetime."+kind, payload)) + b"\n"


def _live(plan, origin, raw):
    if origin["capture"] is None:
        require(raw is None, "no copy allowed for an early loss")
        audited = dict(person=None, controls={})
    else:
        audited = native.audit(raw, origin, plan["schedule"])
    result = scoring.assess(plan, audited)
    if result["entrants"]:
        result["feasibility"] = realized._future_bound(origin, dict(seed=plan["seed"],
                                                                   person=audited["person"]))
    return result


def _reduce(evidence):
    """The same reducer checks acquired data and saved evidence, including all controls."""
    kind = evidence["kind"]
    if kind == "history":
        record(evidence, "kind stock archive_sha256")
        report = archive.build(evidence["stock"])
        require(evidence["archive_sha256"] == report["source_sha256"][archive._RECEIPT],
                "archive inputs changed")
        report.update(verdict="INCONCLUSIVE", learning="UNASSESSED",
                      complete_without_harvest_verdict="INSUFFICIENT_EXPOSURE")
        return report, findings.history(report)
    record(evidence, "kind controls" if kind == "controls" else "kind controls plan native")
    require(encode(evidence["controls"]) == encode(protocol.controls()), "readout control drift")
    if kind == "controls":
        report = dict(evidence["controls"], verdict=evidence["controls"]["constructed"]["verdict"])
        return report, findings.controls(report)
    require(kind == "demo", "unknown study")
    seed = integer(evidence["plan"]["seed"], 0, 2**32-1)
    family, origin = protocol.assignment(seed)
    plan = protocol.plan(family, origin)
    require(encode(plan) == encode(evidence["plan"]), "changed sample or schedule")
    report = _live(plan, origin, evidence["native"])
    return report, findings.demo(report)


def generate(kind, stock=None, seed=None, workdir=None):
    if kind == "history":
        # The registered receipt binds the census and every input used in the recount.
        return dict(kind=kind, stock=stock, archive_sha256=archive._PIN)
    controls = protocol.controls()
    if kind == "controls":
        return dict(kind=kind, controls=controls)
    require(kind == "demo" and workdir is not None, "a CPU demonstration needs a fresh output directory")
    family, origin = protocol.assignment(seed)
    plan = protocol.plan(family, origin)
    raw = native.run(workdir, origin, plan["schedule"]) if origin["capture"] else None
    return dict(kind=kind, controls=controls, plan=plan, native=raw)


def build(evidence, full=False):
    """Produce canonical bytes for the casebook and for byte-for-byte reconstruction."""
    report, observation = _reduce(evidence)
    payload = _file("evidence", evidence)
    result = _file("verdict", dict(evidence_sha256=_sha(payload), **report))
    files = {"evidence.json": payload, "verdict.json": result}
    refs = {path: _sha(data) for path, data in files.items()}
    files.update(review.render(dict(observation, kind=evidence["kind"], references=refs)))
    receipt = _file("receipt", dict(files={path: _sha(data) for path, data in files.items()}))
    files["receipt.json"] = receipt
    brief = dict(ok=True, kind=evidence["kind"], validity="VALID", verdict=report["verdict"],
                 learning=report["learning"], scheduled=False, execution_authority=False,
                 case_id=observation["case_id"], observation=observation["observation"],
                 rival=observation["rival"], limitation=observation["limitation"],
                 next_test=observation["next_test"], facts=observation["facts"],
                 references=refs, receipt_sha256=_sha(receipt))
    if evidence["kind"] == "history":
        brief.update(cohort=report["cohort"], stock=report["stock"],
                     switch={k: report["switch"][k] for k in (
                         "copies", "complete", "complete_without_harvest", "complete_both_signs",
                         "ticks", "gather", "net", "windows")},
                     complete_without_harvest_verdict=report["complete_without_harvest_verdict"])
    elif evidence["kind"] == "demo":
        brief.update({k: report[k] for k in ("seed", "uid", "assigned", "sampled", "entrants",
                      "checks", "exposure", "screen_by_policy", "feasibility", "probe_coverage") if k in report})
    else:
        brief.update(constructed=report["constructed"], fixed=report["fixed"])
    if full:
        brief["report"] = report
    return files, brief


def replay(read, expected=None, full=False):
    """Only fixed package paths are opened. A supplied receipt hash also pins the whole case."""
    receipt = read("receipt.json")
    require(expected is None or expected == _sha(receipt), "unexpected receipt")
    index = unseal(loads(receipt), "lifetime.receipt")
    payload = read("evidence.json")
    require(index["files"]["evidence.json"] == _sha(payload), "evidence digest mismatch")
    evidence = unseal(loads(payload), "lifetime.evidence")
    files, brief = build(evidence, full)
    require(receipt == files.pop("receipt.json") and payload == files.pop("evidence.json"),
            "case does not reproduce")
    for path, content in files.items():
        require(content == read(path), f"{path} does not reproduce")
    return brief
