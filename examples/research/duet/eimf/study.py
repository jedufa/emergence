"""Bridge detached first-probe contrasts to the evidence reducer."""
from hashlib import sha256
from pathlib import Path

from . import evidence, lab
from .protocol import schedule
from .records import digest, require, seal


def _spec(panel):
    # This is a retrospective description of a development study. Setting
    # a threshold here cannot preregister it on already observed outcomes.
    methods = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ("study.py", "lab.py", "protocol.py")}
    protocol = dict(schema=panel["schema"], source=panel["inputs"], methods=methods,
                    task=panel["task"], stock=panel["stock"], mode=panel["mode"],
                    repeats=panel["repeats"], measure="first_shared_probe_vs_unrelated")
    plan = seal("evidence-plan", dict(
        scope=f"{panel['task']}/{panel['stock']}/{panel['mode']}/first-probe",
        route="detached.cpu.w32", capability="LEARN-01", protocol_sha256=digest(protocol),
        controls=["unchanged_sham", "second_prefix", "fixed_policy_rejected"],
        endpoints={f"switch_{i}": dict(range=[-1, 1], threshold=0.1, gap=0.1) for i in (1, 2)}))
    return plan


def _reduce(panel):
    """Report one contrast per entrant and switch, retaining all assigned schedules."""
    plan = _spec(panel)
    rows, draws = {}, []
    exposed = True
    trials = 2*panel["repeats"]
    for case in panel["panels"]:
        origin = str(case["origin"])
        require(origin not in rows, "repeated founding origin")
        rows[origin] = {}
        for repeat in range(panel["repeats"]):
            s = schedule(panel["task"], case["origin"], repeat)
            require(s.entry == 57600 and s.changes == case["changes"][repeat],
                    "mismatched assignment")
            # Bind the actual order and feedback draws. Different exposure
            # or stock conditions on the same schedules are dependent.
            draws.append(digest((s.task, s.entry, s.changes, s.packets)))
        a, b = (case["counts"][arm] for arm in ("informative", "unrelated"))
        require(a == case["counts"]["sham"], "sham first-probe mismatch")
        for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
            exposed &= x["exposed"] == y["exposed"] == trials
            rows[origin][f"switch_{i}"] = (x["first_probe"] - y["first_probe"])/trials

    require(len(rows) == panel["assessed"] == 126, "an incomplete panel cannot enter the study")
    assignment = seal("evidence-assignment", dict(
        id=plan["payload"]["scope"]+"/development", mode="characterization",
        tick=57600, plan_sha256=plan["sha256"], origins=list(rows), schedules=sorted(set(draws))))
    checks = dict.fromkeys(evidence.CHECKS, False)
    # The analytical archive has no demonstrated admissible learner or
    # externally verified independent origin sample for this estimand.
    checks.update(integrity=True, provenance=True, branch_identity=True, route_supported=True,
                  adequate_exposure=exposed)
    study = seal("evidence-study", dict(
        assignment=assignment, checks=checks, rows=rows,
        controls=dict(unchanged_sham=True, second_prefix=True,
                      fixed_policy_rejected=panel["joint"]["fixed"]["pairs"] == 0)))
    return dict(schema="eimf.evidence-input.v1", plan=plan, studies=[study])


def build(*, task="T2", stock="32", mode="autonomous", repeats=8):
    return _reduce(lab.build(task=task, stock=stock, mode=mode, repeats=repeats))
