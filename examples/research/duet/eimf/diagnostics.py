"""Descriptive diagnoses. Each row has its own claim, scope and evidence."""
from collections import Counter

from . import (accessibility, compensation, discovery, gpu, history, inheritance, investigate,
               observation, readout, realized, selection, threshold)
from .records import digest, require

READERS = {"history": history, "threshold": threshold, "realized": realized, "compensation": compensation,
           "readout": readout, "accessibility": accessibility, "selection": selection,
           "observation": observation, "investigate": investigate, "discovery": discovery,
           "inheritance": inheritance, "gpu": gpu}


def collect():
    # Keep one full reconstruction in memory for score interventions.
    t = threshold.build(include_pairs=True)
    c = compensation.analyze(t)
    m = readout.analyze(t)
    del t["pairs"]
    for row in t["subjects"]:
        del row["bases"]
    result = {k: mod.build() for k, mod in READERS.items()
              if k not in ("threshold", "compensation", "readout")}
    result.update(threshold=t, compensation=c, readout=m)
    return result


def _individuals(t, access, comp, panel):
    edits = {r["seed"]: r for r in access["subjects"]}
    future = {r["seed"]: r for r in panel["subjects"]}
    require(len(future) == len(edits) == len(t["subjects"]) == t["population"]["entered"],
            "unpaired threshold and point-edit subjects")
    subjects = []
    for r in t["subjects"]:
        seed, uid = r["seed"], r["uid"]
        require(seed in edits and edits[seed]["uid"] == uid, "identity mismatch in edit study")
        require(seed in future and future[seed]["uid"] == uid, "identity mismatch in sign bound")
        shifts = [s["contrast"] for s in comp["grid"] if s["method"] == "contrast"
                  and seed in s["origins"]]
        blocked = []
        if not r["width"]:
            blocked.append("empty_circuit")
        elif not r["driven_rows"]:
            blocked.append("no_energy_input_path")
        elif not r["relative_motor_rows"]:
            blocked.append("no_input_path_to_relative_scores")
        if not r["relaxed_possible_stocks"]:
            blocked.append("fixed_context_readout_excluded")
        if abs(r["scent_slope"])*32 <= 96:
            blocked.append("insufficient_scent_span")
        if future[seed]["reason"] != "unresolved":
            blocked.append("no_reset_private_threshold_excluded")
        changed = r["native"]
        if not changed["state_changed"]:
            follow = "Trace energy access and clipping from the archived prefix."
        elif not changed["score_changed"]:
            follow = "Compare private magnitudes, signs and outgoing coefficients."
        elif not changed["winner_changed"]:
            follow = "Inspect score margins at the identical decision."
        elif shifts:
            follow = "Reconstruct a physically attainable pair before interpreting the scent intervention."
        else:
            follow = "Compare the middle contrast to both anchor margins and the five competing actions."
        subjects.append(dict(origin=seed, uid=uid, scope="CPU entry, five frozen stock contexts",
                             limitations=blocked, stock_bounds=r["stock_bounds"], counts=changed,
                             positive_energy_bound=future[seed],
                             assisted_scent_offsets=shifts, single_edit_gains=edits[seed].get("first_gains"),
                             follow_up=follow, learning="INSUFFICIENT_EVIDENCE"))
    return subjects


def diagnose(sections):
    h, t, c, a = (sections[k] for k in ("history", "threshold", "compensation", "accessibility"))
    w = sections["observation"]["waves"][-1]
    d = sections["inheritance"]["cohort"]
    require(c["source_pairs_sha256"] == t["pairs_sha256"]
            and sections["readout"]["source_pairs_sha256"] == t["pairs_sha256"]
            and sections["selection"]["landscape_sha256"] == a["direct"]["landscape_sha256"]
            and h["cohort"]["entrants"] == t["population"]["entered"] == a["entered"]
            and h["cohort"]["assigned"] == a["assignments"] == t["population"]["assigned"],
            "incompatible evidence versions")
    panel = sections["realized"]["panel"]
    people = _individuals(t, a, c, panel)
    drives = sum(bool(r["driven_rows"]) for r in t["subjects"])
    relative = sum(bool(r["relative_motor_rows"]) for r in t["subjects"])
    movement = sum(bool(r["counts"]["middle_switched"]) for r in people)
    stocks = h["living"]["stocks"]
    direct = a["direct"]
    stages = []

    def add(name, status, source, finding, follow_up):
        stages.append(dict(stage=name, status=status, evidence=source, finding=finding,
                           next_investigation=follow_up))

    add("Observability", "LIMITATION", "threshold",
        "Private recurrence receives energy. Distinct cue histories with identical incoming "
        "energy and initial state cannot be distinguished on this path.",
        "Vary cue histories at identical energy. Audit other memory channels independently.")
    add("Connectivity", "PARTIAL", "threshold",
        f"Of {len(people)} entrants, {drives} have an input-driven row and {relative} have "
        "a path to unequal action contributions.",
        "Track cancellation along those paths before increasing network size.")
    add("Representability", "BOUNDED", "accessibility",
        f"{direct['solutions']}/{direct['combinations']} three-allele settings express the "
        "six requested choices on an engineered background.",
        "Require an admissible living controller with documented costs.")
    blocked = len(people) - panel["bounds"].get("unresolved", 0)
    add("Reachability", "LIMITATION" if blocked else "UNRESOLVED", "realized",
        f"For {blocked}/{len(people)} entrants, fixed gain 96, the original weights, positive "
        "energy at surviving updates and no reset exclude a private middle shift with stable "
        "anchors at −16 and +16 under matched present observations.",
        "Measure behavior mediated by physiology separately and audit other sensory pathways.")
    add("Retention", "PARTIAL", "observation",
        f"At tick {w['tick']:,}, {w['hidden']}/{w['sampled']} sampled individuals retained "
        f"distinct states after 64 synthetic updates. {w['action']} changed the winning action.",
        "Check whether a retained distinction is useful under physically reachable distractors.")
    add("Integration", "LIMITATION", "threshold",
        "Fixed additive scent scores exclude instantaneous reversal of extreme rest and "
        "gather order under matched other observations and deterministic ties.",
        "Keep full order reversal as a leakage control. Investigate threshold shifts separately.")
    excluded = len(people) - t["relaxed_possible_subjects"]
    add("Expression", "LIMITATION" if excluded else "UNRESOLVED", "threshold",
        f"{movement} entrants switched the middle action directly. For {excluded}/{len(people)} "
        "entrants even relaxed private signs exclude a simultaneous stable anchor pair and "
        "middle shift across the five observed settings.",
        "Separate score spacing, reachable signs and the five other actions.")
    add("Utility", "UNRESOLVED", "history",
        f"At stock 8, {stocks['8']['complete_without_harvest']} of {stocks['8']['complete']} "
        "complete switched copies received no harvest.",
        "Pair a common future after informative and unrelated experiences, then count exposure.")
    add("Affordability", "UNRESOLVED", "history",
        "The restored histories contain costs but no matched price intervention on a demonstrated learner.",
        "Vary the cost alone and compare net benefit, health, survival and reproductive opportunity.")
    add("Evolvability", "BOUNDED", "accessibility and selection",
        f"The constrained grid takes {direct['minimum_edits']} edits from a zero row. "
        "Strict improvement stalls at 5/6. Accepting ties permits neutral paths. "
        f"{a['attempts']:,} point edits on archived genomes describe only first neighbors.",
        "Measure precursor fitness and proposal frequency before inferring an evolutionary bottleneck.")
    add("Establishment", "UNRESOLVED", "inheritance",
        f"{d['survived']} of {d['entrants']} selected entrants persisted to the endpoint "
        "during a mutation freeze. No controlled introductions were measured.",
        "Pair precursor and capable introductions with matched sham introductions in separate worlds.")
    add("Inheritance", "PARTIAL", "inheritance",
        f"{d['frozen_births']:,} archived births permit transmission analysis. "
        "Inheritance of a learned response remains unresolved.",
        "Compare naive descendants with ancestors on the same assay, separating copied state.")
    return dict(schema="eimf.diagnosis.v1", mode="characterization",
                scopes="Each stage names its source. Cohorts are never pooled or scored as one ladder.",
                stages=stages, subjects=people,
                reasons=dict(Counter(k for p in people for k in p["limitations"])),
                evidence_sha256={k: digest(v) for k, v in sections.items()},
                capability={"LEARN-01": "INSUFFICIENT_EVIDENCE", "REV-01": "INSUFFICIENT_EVIDENCE",
                            "TRANS-01": "NOT_ASSESSED", "PLAN-01": "NOT_ASSESSED"},
                execution_authority=False)


def build():
    return diagnose(collect())


def markdown(result):
    lines = ["## Computational and evolutionary diagnoses", "", result["scopes"], "",
             "| Stage | Evidence | Finding | Next investigation |",
             "|---|---|---|---|"]
    for r in result["stages"]:
        lines.append(f"| {r['stage']} | {r['status'].lower()} ({r['evidence']}) | "
                     f"{r['finding']} | {r['next_investigation']} |")
    return "\n".join(lines)
