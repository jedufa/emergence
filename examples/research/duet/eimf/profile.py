"""Report time-specific evidence by capability without a global score."""
from . import evidence
from .records import digest, integer, record, require, unseal

# Stable identifiers from the original EIMF design, section 5. The labels
# navigate the catalogue. They do not claim implementational coverage.
CATALOGUE = {
    "RESP-01": "Response", "CTX-01": "Context", "REG-01": "Regulation",
    "HIST-01": "History", "MEM-02": "Useful memory", "LEARN-01": "Acquisition",
    "LEARN-02": "Efficiency", "REV-01": "Flexibility", "SOLVE-01": "Novel solution",
    "GEN-01": "Generalization", "TRANS-01": "Transfer", "PRED-01": "Predictive structure",
    "PRED-02": "Anticipation", "INFO-01": "Information seeking",
    "GOAL-01": "Outcome sensitivity", "CHOICE-01": "Decision quality",
    "MODEL-01": "Transition knowledge", "CAUSE-01": "Intervention", "PLAN-01": "Planning",
    "META-01": "Learning to learn", "UNC-01": "Uncertainty use", "COLL-01": "Collective solution",
    "CTRL-01": "Controllability", "AUTO-01": "Autonomy", "ROB-01": "Robustness",
    "NOV-01": "Discovery", "EVO-01": "Inherited gain", "BREADTH-01": "Scope",
}
UNASSESSED = "NOT_ASSESSED"
LIMITED = "INSUFFICIENT_EVIDENCE"


def _profile(study, route, waves, source):
    grid = []
    for key, name in CATALOGUE.items():
        states = [w["results"].get(key, {}).get("state", UNASSESSED) for w in waves]
        grid.append(dict(capability=key, name=name, states=states))
    return dict(schema="eimf.profile.v1", study=study, route=route, waves=waves,
                grid=grid, source=source, catalogue_sha256=digest(CATALOGUE),
                scope="Each cell is local to its protocol, sample and observation tick. "
                      "No carry-forward, pooled trend, inference of loss or global score.",
                execution_authority=False)


def historical(observations):
    """Describe the two genuine W32 sampling waves, without inventing formal trials."""
    waves = []
    for row in observations["waves"]:
        results = {
            "HIST-01": dict(state=LIMITED, reasons=["DEVELOPMENT_PANEL", "ARTIFICIAL_HISTORY"],
                            assigned=row["assigned"], sampled=row["sampled"], exposed=row["exposed"],
                            hidden=row["hidden"], scores=row["score"], actions=row["action"]),
            "NOV-01": dict(state=LIMITED, reasons=["HYPOTHESES_ONLY"],
                           drawn=sum(g["selected"] for g in observations["review"]
                                     if g["tick"] == row["tick"])),
        }
        waves.append(dict(tick=row["tick"], results=results))
    return _profile(observations["study"], "cpu.w32", waves, digest(observations))


def reduce(data):
    """Recompute every status from its original evidence, rejecting unregistered cells."""
    body = unseal(data, "profile-input")
    record(body, "study route ticks plans waves")
    for field in ("study", "route"):
        evidence._name(body[field])
    ticks, plans, raw = body["ticks"], body["plans"], body["waves"]
    require(type(ticks) is list and ticks and type(raw) is list and len(ticks) == len(raw),
            "expected one complete wave per planned tick")
    for t in ticks:
        integer(t, 0, 2**64-1)
    require(ticks == sorted(set(ticks)), "expected increasing absolute ticks")
    require(type(plans) is dict and plans and plans.keys() <= CATALOGUE.keys(),
            "expected registered EIMF capability IDs")
    for key, plan in plans.items():
        spec = evidence._registry(plan)
        require(spec["route"] == body["route"] and spec["capability"] == key,
                "profile route or capability mismatch")

    # A study belongs to one wave. Never duplicate a study under a new
    # observation time. Cross-time remeasurement of an origin is dependent.
    waves, seen = [], set()
    development_origins, development_schedules = set(), set()
    for tick, wave in zip(ticks, raw, strict=True):
        record(wave, "tick studies")
        require(type(wave["tick"]) is int and wave["tick"] == tick, "mismatched observation tick")
        evidence._same_keys(wave["studies"], plans)
        for key, studies in wave["studies"].items():
            require(type(studies) is list, "expected study list per capability")
            for study in studies:
                body_study = unseal(study, "evidence-study")
                assignment = unseal(body_study["assignment"], "evidence-assignment")
                if assignment["mode"] != "confirmation":
                    development_origins.update(evidence._names(assignment["origins"]))
                    development_schedules.update(evidence._names(assignment["schedules"]))

    for tick, wave in zip(ticks, raw, strict=True):
        results = {}
        for key in sorted(plans):
            result = evidence.assess(dict(schema="eimf.evidence-input.v1", plan=plans[key],
                                          studies=wave["studies"][key]),
                                     tick=tick, development_origins=development_origins,
                                     development_schedules=development_schedules)
            for study in result["studies"]:
                identity = key, study["id"]
                require(identity not in seen, "a study appeared at multiple observation ticks")
                seen.add(identity)
            results[key] = result
        waves.append(dict(tick=tick, results=results))
    return _profile(body["study"], body["route"], waves, data["sha256"])


def markdown(result):
    waves = result["waves"]
    lines = [f"## {result['study']} ({result['route']})", "", result["scope"], "",
             "| Capability | " + " | ".join(f"Tick {w['tick']:,}" for w in waves) + " |",
             "|---|" + "---|"*len(waves)]
    for row in result["grid"]:
        values = [state.replace("_", " ").lower() for state in row["states"]]
        lines.append(f"| {row['capability']} · {row['name']} | " + " | ".join(values) + " |")
    lines.extend(["", "Each reason applies only to the named measurement. Blank study lists "
                  "and unused capabilities are unassessed. A change in the evidence available "
                  "can change the label even if the underlying ability stays the same.", ""])
    for wave in waves:
        for key, r in wave["results"].items():
            if "sampled" in r:
                lines.append(f"- Tick {wave['tick']:,} · {key} · {r['exposed']}/{r['sampled']} "
                             f"sampled individuals had contrasting histories and private rows. "
                             f"{r['hidden']} retained a difference and {r['actions']} changed action.")
            elif "drawn" in r:
                lines.append(f"- Tick {wave['tick']:,} · {key} · {r['drawn']} review cases including losses.")
            else:
                for study in r["studies"]:
                    reasons = ", ".join(study["reasons"]) or study["state"]
                    lines.append(f"- Tick {wave['tick']:,} · {key} · {study['id']} · {reasons}")
    return "\n".join(lines)
