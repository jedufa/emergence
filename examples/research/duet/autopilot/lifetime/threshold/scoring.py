"""Pure reduction of audited, individual W32 decisions. Each fork has its own ledger."""
from ....eimf import threshold
from ....eimf.records import require
from .protocol import ARMS, ENTRY, SIGNS, SUPPLIED


def ledger(rows):
    amounts = [r["intake"] for r in rows]
    credits = sum(max(0, v) for v in amounts)
    losses = sum(max(0, -v) for v in amounts)
    fees = sum(r["fee"] for r in rows)
    activity = sum(r["action"] != 0 for r in rows)
    movement = sum(r["move"] for r in rows)
    net = credits - losses - fees - activity - movement
    if rows:
        require(net == rows[-1]["after"] - rows[0]["before"], "energy ledger drift")
    return dict(earned=credits, lost=losses, upkeep=fees, activity=activity, movement=movement,
                net=net, damage=sum(r["health"]-r["remaining"] for r in rows),
                died=bool(rows and not rows[-1]["alive"]))


def target(cue, positive):
    return 5 if cue > 0 or cue == 0 and positive else 0


def window(rows, positive):
    """16 scheduled choices, independent of how many survive to the window."""
    middle = [r for r in rows if r["cue"] == 0]
    feedback = [r for r in middle if r["action"] == 5]
    received = [r for r in feedback if r["alive"]]
    follow = [r for r in middle if received and r["tick"] > received[0]["tick"]]
    correct = [int(r["action"] == target(r["cue"], positive)) for r in rows]
    m = sum(r["action"] == target(0, positive) for r in middle)
    low, high = (sum(r["action"] == target(cue, positive) for r in rows if r["cue"] == cue)
                 for cue in (-1, 1))
    a = low + high
    return dict(scheduled=16, live=len(rows), middle=8, middle_live=len(middle),
                gathered=len(feedback), positive=sum(r["good"] for r in received),
                negative=sum(not r["good"] for r in received), updates=len(received),
                later_opportunities=len(follow), exposed=bool(follow),
                middle_correct=m, low_correct=low, high_correct=high, anchor_correct=a, correct=m+a,
                own_payoff_correct=sum(r["action"] == (5 if r["good"] else 0) for r in rows),
                last_middle_correct=sum(x for r, x in zip(rows[8:], correct[8:]) if not r["cue"]),
                six_of_eight=next((k for k in range(8, len(rows)+1) if sum(correct[k-8:k]) >= 6), None),
                actions=[sum(r["action"] == i for r in rows) for i in range(7)],
                energy=ledger(rows))


def _branch(s, sign, arm, rows, futures, anchors):
    windows = []
    for phase, start in enumerate((0, s["first"], s["first"]+s["second"])):
        end = start+16
        expected = (sign == 1) != (phase == 1)
        w = window(rows[start:end], expected)
        key = sign, arm, phase
        probe, edges = futures[key], anchors[key]
        live = len(rows) >= end and bool(rows[end-1]["alive"])
        require(bool(probe) == live and len(edges) == 2*live, "common future coverage")
        present = None
        if live:
            first = probe[0]
            require(first["tick"] == ENTRY+end and first["cue"] == 0 and
                    first["good"] == expected, "wrong first common offer")
            present = {k: first[k] for k in
                       ("tick", "uid", "age", "site", "before", "health", "stock", "fee",
                        "source_terrain", "source_jungle", "source_wdl", "source_waste",
                        "source_impact", "source_pending", "features")}
        answer = probe[0]["action"] if live else None
        prefix, continuation = ledger(rows[:end]), ledger(probe)
        w.update(phase=phase, start_tick=ENTRY+start, end_exclusive=ENTRY+end,
                 middle_target=target(0, expected), first_probe=answer,
                 probe_correct=answer == target(0, expected), present=present,
                 anchor_probes=[r["action"] for r in edges],
                 strict_probe=live and all(r["scores"].count(max(r["scores"])) == 1
                                          for r in [*edges, probe[0]]),
                 continuation=continuation, continuation_choices=len(probe),
                 entry_through_probe_net=prefix["net"]+continuation["net"],
                 total_damage=prefix["damage"]+continuation["damage"],
                 survived_probe=bool(live and len(probe) == 4 and probe[-1]["alive"]))
        windows.append(w)
    return dict(polarity=sign, arm=arm, scheduled=len(s["cues"]), live=len(rows),
                target_basis="switched schedule for this polarity, except own_payoff_correct",
                actions=[sum(r["action"] == i for r in rows) for i in range(7)],
                energy=ledger(rows), windows=windows)


def _contrast(a, b):
    """Scheduled first-answer gain is split into opportunity and common-live contributions."""
    both = a["present"] is not None and b["present"] is not None
    diff = int(a["probe_correct"]) - int(b["probe_correct"])
    return dict(both_live=both, both_complete=a["continuation_choices"] == b["continuation_choices"] == 4,
                present_matched=both and a["present"] == b["present"],
                first_probe=diff, shared_gain=diff if both else 0, availability_gain=0 if both else diff,
                middle=a["middle_correct"]-b["middle_correct"],
                whole=a["correct"]-b["correct"],
                continuation_net=a["continuation"]["net"]-b["continuation"]["net"],
                combined_net=a["entry_through_probe_net"]-b["entry_through_probe_net"],
                damage=a["total_damage"]-b["total_damage"],
                survival=int(a["survived_probe"])-int(b["survived_probe"]))


def _passes(w):
    return (w["exposed"] and w["middle_correct"] >= 6
            and w["low_correct"] >= 3 and w["high_correct"] >= 3)


def _readout(a, b):
    """Compare fresh low, middle and high choices across opposite real histories."""
    result = dict(available=False, present_matched=False, qualified=False, strict=False)
    if a["present"] is None or b["present"] is None:
        return result
    result.update(available=True, present_matched=a["present"] == b["present"])
    if result["present_matched"]:
        def choices(w):
            low, high = w["anchor_probes"]
            return [low, w["first_probe"], high], w["strict_probe"]
        result.update(threshold._classify(choices(a), choices(b)))
    return result


def classify(*, exposed, calibrated, passes, benefit, specificity):
    """A local behavioral screen. Neither a population test nor a learning classifier."""
    if not exposed:
        return "INSUFFICIENT_EXPOSURE"
    if not calibrated:
        return "INCONCLUSIVE"
    if not passes:
        return "BELOW_TARGET"
    if benefit and specificity:
        return "SUPPORTED_EFFECT"
    return "INCONCLUSIVE"


def assess(plan, audited):
    """A schedule pair is a single development case, never independent replication."""
    person = audited["person"]
    base = dict(seed=plan["seed"], uid=plan["uid"], assigned=1, entrants=int(person is not None),
                sampled=int(plan["uid"] is not None), learning="INSUFFICIENT_EVIDENCE",
                scope="One paired development schedule. Provisional individual T1 screen only.",
                execution_authority=False)
    if person is None:
        return dict(base, verdict="INSUFFICIENT_EXPOSURE", exposure_reason="lost_before_entry",
                    branches=[], controls=audited["controls"])
    require(person["uid"] == plan["uid"], "individual changed")
    by_arm = {}
    for arms, names in ((ARMS, ("traces", "futures", "anchors")),
                        (SUPPLIED, ("supplied", "supplied_futures", "supplied_anchors"))):
        traces, probes, edges = (audited[k] for k in names)
        require(set(traces) == {(sign, arm) for sign in SIGNS for arm in arms}, "arm membership")
        for sign in SIGNS:
            for arm in arms:
                by_arm[sign, arm] = _branch(plan["schedule"], sign, arm,
                                            traces[sign, arm], probes, edges)

    def w(sign, arm, phase):
        return by_arm[sign, arm]["windows"][phase]

    def all_windows(arm):
        return [w(sign, arm, phase) for phase in (1, 2) for sign in SIGNS]

    def screened(arm):
        return all(map(_passes, all_windows(arm)))

    groups = []
    for phase in (1, 2):
        reset = "reset"+str(phase)
        for sign in SIGNS:
            a = w(sign, "switch", phase)
            require(a == w(sign, "sham", phase), "sham probe mismatch")
            rivals = {k: _contrast(a, w(sign, k, phase))
                      for k in ("scrambled", "steady", "fixed", reset)}
            groups.append(dict(phase=phase, polarity=sign, comparisons=rivals))
    require(not screened("fixed"), "fixed policy passed both polarities")
    calibrated = screened("adaptive")
    switched = all_windows("switch")
    shuffled = all_windows("scrambled")
    exposed = all(x["exposed"] and x["present"] is not None for x in switched+shuffled)
    # Both changes must favor the informative arm across opposite polarities.
    # An advantage accounted for only by survival or by a different current
    # state cannot establish specificity in this narrow development screen.
    readouts = [_readout(w(1, "switch", i), w(-1, "switch", i)) for i in (0, 1, 2)]
    benefit = True
    specificity = all(x["qualified"] for x in readouts[1:])
    for phase in (1, 2):
        for other in ("scrambled", "fixed"):
            pair = [r["comparisons"][other] for r in groups if r["phase"] == phase]
            benefit &= (all(x["both_live"] and x["damage"] <= 0 and x["survival"] >= 0 for x in pair)
                        and sum(x["combined_net"] for x in pair) > 0
                        and sum(x["continuation_net"] for x in pair) > 0)
            specificity &= (sum(x["middle"] for x in pair) > 0
                            and sum(x["shared_gain"] for x in pair) > 0
                            and all(x["both_live"] for x in pair))
            if other == "scrambled":
                specificity &= all(x["present_matched"] for x in pair)
        for sign in SIGNS:
            a = w(sign, "switch", phase)
            stable = w(sign, "steady", phase)
            specificity &= (a["anchor_probes"] == [0, 5] and a["probe_correct"]
                            and a["anchor_correct"] >= stable["anchor_correct"]
                            and min(stable["low_correct"], stable["high_correct"]) >= 3)
    checks = dict(exposed=exposed, calibrated=calibrated, passes=screened("switch"),
                  benefit=benefit, specificity=specificity)
    return dict(base, verdict=classify(**checks), checks=checks,
                controls=audited["controls"], screen_by_policy={a: screened(a) for a in
                    ("switch", "fixed", "adaptive", "scrambled")},
                exposure={k: sum(x["exposed"] for x in all_windows(k))
                          for k in ("switch", "scrambled")},
                probe_coverage={arm: sum(x["present"] is not None for x in all_windows(arm))
                                for arm in (*ARMS, *SUPPLIED)},
                opposite_readouts=readouts, branches=list(by_arm.values()), contrasts=groups)
