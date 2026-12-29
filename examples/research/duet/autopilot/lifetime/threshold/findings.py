"""Translate a reduced record to one reviewable observation and one unscheduled test."""


def history(data):
    c, arm = data["cohort"], data["switch"]
    missed = arm["complete_without_harvest"]
    return dict(case_id="stock-"+data["stock"], title="Did the historical copies receive feedback?",
                selection="All assigned origins, including losses. Two dependent switched copies per "
                          "sampled UID. Completion includes a fatal final decision.",
                observation=f"Of {arm['copies']} switched copies scheduled at stock {data['stock']}, "
                            f"{arm['complete']} completed the schedule. {missed} of those never gathered "
                            "and received no gathering feedback.",
                facts={"Assigned founders": str(c["assigned"]), "Sampled individuals": str(c["sampled"]),
                       "Entered the assay": str(c["entrants"]),
                       "Live decisions / scheduled": f"{arm['ticks']} / {arm['scheduled_ticks']}",
                       "Gather actions": str(arm["gather"]), "Net energy": str(arm["net"]),
                       "Completed with both actions and both surviving signs in each change window":
                           str(arm["complete_both_signs"]),
                       "Switched and sham counters": "Identical for every paired copy"},
                verdict="Insufficient exposure for the non-gathering completers.",
                limitation="The other copies need separate checks. Archived counts cannot establish a "
                           "subsequent middle choice after feedback or an effect on learning.",
                rival="A fixed reluctance to gather can produce complete schedules without testing the food.",
                next_test="Does a surviving sample at the middle scent alter a later choice?",
                arms=["Voluntary exposure", "Matched controlled exposure", "Scrambled consequences"],
                ticks_per_arm=80, change="Look for changed middle choices and higher net energy on a common probe.",
                stop="Stop if a branch has no surviving middle sample followed by another opportunity.")


def controls(data):
    return dict(case_id="threshold-controls", title="Can the reader detect a threshold shift?",
                selection="Two imposed histories per constructed controller. No living individuals.",
                observation="After a common balance of 50 the middle choice switches between gathering "
                            "and resting. Low stays rest and high stays gather.",
                facts={"Imposed balances": "10 then 50 and 90 then 50",
                       "Shift control": data["constructed"]["verdict"],
                       "Fixed control": data["fixed"]["verdict"]},
                verdict="The reader detects conditional expression and rejects the fixed threshold.",
                limitation="Neither acquisition under real consequences nor any benefit was tested.",
                rival="The chosen states may be unreachable through voluntary gathering.",
                next_test="Do real middle payoffs induce a beneficial threshold shift?",
                arms=["Switched consequences", "Scrambled consequences", "Sham copy"],
                ticks_per_arm=80, change="Require a later, more profitable choice after real feedback.",
                stop="Stop if the sham differs from the original or the individual receives no feedback.")


def demo(data):
    uid, seed = data["uid"], data["seed"]
    brief = dict(case_id=f"threshold-{seed}", title="Does gathering feedback change the next threshold?",
                 selection=f"One registered founder {seed}, UID {uid}. Both starting polarities belong "
                           "to the same individual. No outcome filter.",
                 next_test="Does the effect persist with matched total profitability and a new cue order?",
                 arms=["Matched profitable middle", "Matched harmful middle", "Scrambled middle"],
                 ticks_per_arm=80, change="Require a selective shift and higher continuation energy "
                                          "with the same current observation.",
                 stop="Stop on loss of exposure, unmatched probes or any sham discrepancy.")
    if not data["entrants"]:
        return dict(brief, observation="The assigned origin supplied no living entrant.",
                    facts={"Assigned founders": "1", "Sampled individuals": str(data["sampled"]),
                           "Entered the assay": "0"},
                    verdict="Insufficient exposure.", limitation="No choice could be measured.",
                    rival="Loss before observation is enough to explain the missing behavior.",
                    next_test="Can a preassigned cohort reach the assay and sample the middle scent?")
    rows = [r for r in data["branches"] if r["arm"] == "switch"]
    changes = [w for row in rows for w in row["windows"][1:]]
    live = sum(w["middle_live"] for w in changes)
    gathers = sum(w["gathered"] for w in changes)
    updates = sum(w["updates"] for w in changes)
    bound = data["feasibility"]
    limit = ("At a matched present with positive surviving updates, the inherited policy at gain "
             f"96 cannot flip the middle while preserving both anchors ({', '.join(bound['exclusions'])})."
             if bound["exclusions"] else "The structural bound did not exclude a private shift.")
    pairs = [g["comparisons"]["scrambled"] for g in data["contrasts"]]
    coverage = data["probe_coverage"]
    if min(coverage["adaptive"], coverage["fixed"]) < 4:
        limit += " Supplied controls missed probes, so the full comparison lacks calibration."
    facts = {"Surviving middle updates in change windows": str(updates),
             "Windows with a later middle opportunity after feedback": f"{data['exposure']['switch']} / 4",
             "Scrambled windows with that opportunity": f"{data['exposure']['scrambled']} / 4",
             "Correct first middle probes after changes": f"{sum(w['probe_correct'] for w in changes)} / 4",
             "Sham and parent checks": "Exact",
             "Supplied timing control reached the window target": str(data["checks"]["calibrated"]),
             "Fixed control reached the window target": str(data["screen_by_policy"]["fixed"]),
             "Supplied timing and fixed probes available out of four each":
                 f"{coverage['adaptive']} and {coverage['fixed']}",
             "Switched and scrambled first probes with identical current state":
                 f"{sum(x['present_matched'] for x in pairs)} / 4",
             "Matched present across opposite switched histories":
                 f"{sum(x['present_matched'] for x in data['opposite_readouts'][1:])} / 2",
             "Common live first-answer gain over scrambled": str(sum(x["shared_gain"] for x in pairs)),
             "Continuation net differences vs scrambled on jointly complete probes":
                 ", ".join(str(x["continuation_net"]) if x["both_complete"] else "missing" for x in pairs),
             "Energy benefit demonstrated over both controls": str(data["checks"]["benefit"]),
             "Scent contrast width": str(bound["width"])}
    for row in rows:
        label = "Initially good" if row["polarity"] == 1 else "Initially harmful"
        facts[label+" middle probes after changes"] = ", ".join(
            {0: "rest", 5: "gather", None: "missing"}.get(w["first_probe"], "other")
            for w in row["windows"][1:])
        facts[label+" net energy over the factual schedule"] = str(row["energy"]["net"])
    short = data["verdict"] == "INSUFFICIENT_EXPOSURE"
    if short:
        brief.update(next_test="Does controlled exposure to opposite outcomes enable a later choice?",
                     arms=["Voluntary sampling", "Controlled middle sample", "Scrambled sample"])
    return dict(brief, observation=f"UID {uid} gathered on {gathers} of {live} live middle offers "
                "in the four post-change windows. The schedule included 32 such opportunities.",
                facts=facts, verdict=data["verdict"]+" on this individual schedule.",
                limitation=limit+" One schedule cannot establish lifetime learning. The timing control "
                            "uses an external rule unavailable to the inherited controller.",
                rival="A fixed reluctance to gather can prevent a new sample after a switch. "
                      "That leaves a response to that payoff untested." if short
                else "A fixed threshold or sensitivity to overall energy can mimic an association.")
