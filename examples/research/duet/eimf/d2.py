"""Read-only W32 D2 history audit and detached T1 assessment.

The subject is always UID 1, determined before execution. No result or
detached copy goes back to the world. The native producer owns physics.
"""
from hashlib import sha256
from pathlib import Path
import re

from . import VERSION, evidence, profile, protocol
from .records import digest, integer, require, seal

COLUMNS = ("tick uid cue feedback observed_feedback state_before state_after "
           "action masked_action energy_before energy_after alive").split()
# After each T1 change, fork at change + 16 before the next offer. The last
# family has unequal, non-packet-aligned delays to challenge a timing shortcut.
GAPS = {"reversal": (0, 0), "retention": (8, 8), "novel": (19, 47)}


def transition(genome, states, state, cue, feedback):
    return integer(genome[state*9 + 3*(cue+1) + feedback+1], 0, states-1)


def detached(origin, genome, states):
    """Forced histories. Clamp basal logits to zero, then query one neutral cue.

    The seven-way winner equals the favoured action because its bonus is
    positive. Target and schedule never enter the transition or readout.
    """
    s = protocol.schedule("T1", origin, repeat=0, entry=0)
    probes = []
    for arm in ("informative", "unrelated", "reset"):
        for positive in (True, False):
            state = 0
            offers = iter(s.offers(positive, arm))
            for i, change in enumerate(s.changes):
                # Probes are performed on disposable copies. Preserve the
                # continuous exposure history across both reversals.
                for offer in offers:
                    cue = (offer.cue > 0) - (offer.cue < 0)
                    state = transition(genome, states, state, cue, 1 if offer.good else -1)
                    if offer.tick + 1 == change + 16:
                        break
                for name, gaps in GAPS.items():
                    copy = state
                    for _ in range(gaps[i]):
                        copy = transition(genome, states, copy, 0, 0)
                    if arm == "reset":
                        copy = 0
                    winner = genome[72 + 3*copy + 1]
                    target = next(s.probes(i, positive)).target
                    probes.append([arm, int(positive), i, name, copy, winner, target])
    contrasts = {}
    for family in GAPS:
        def correct(arm):
            return sum(p[-2] == p[-1] for p in probes if p[0] == arm and p[3] == family)
        contrasts[family] = (correct("informative") - correct("unrelated")) / 4
    return dict(origin=origin, changes=list(s.changes), contrasts=contrasts, probes=probes,
                schedule_sha256=digest([s.task, s.entry, s.changes, s.packets]))


def _history(req, w, genomes):
    """Validate a complete focal prefix, including any last fatal decision."""
    origin, arm = w["origin"], w["arm"]
    history = w["history"]
    require(type(history) is list and bool(history) is req["trace"], "trace coverage mismatch")
    state, alive, energy = 0, True, None
    rows = []
    for tick, h in enumerate(history):
        require(alive and tick < w["ticks"], "history continues after death or end")
        integer(h["uid"], 1, 1)
        integer(h["tick"], tick, tick)
        genome = h["genome"]
        require(type(genome) is list and len(genome) == 96, "invalid D2 genome")
        if origin not in genomes:
            for j, allele in enumerate(genome):
                integer(allele, 0, req["states"]-1 if j < 72 else 6)
            genomes[origin] = genome
        require(digest(genome) == digest(genomes[origin]), "founder genome drift")
        cue, physical, observed = (integer(h[k], -1, 1)
                                   for k in ("cue", "feedback", "observed_feedback"))
        integer(h["action"], 0, 6)
        integer(h["masked_action"], 0, 6)
        require(not physical or h["action"] == 5, "harvest feedback without gather")
        if state == 0 or arm in ("masked", "inactive", "baseline"):
            require(h["masked_action"] == h["action"], "impossible state-zero contrast")
        require(integer(h["state_before"], 0, req["states"]-1) == state, "broken state chain")
        if arm == "adaptive":
            if cue and physical:
                state = int(cue == physical)
        elif arm != "baseline":
            require(observed == (0 if arm == "uninformative" else physical), "feedback mismatch")
            state = transition(genome, req["states"], state, cue, observed)
        require(integer(h["state_after"], 0, req["states"]-1) == state, "transition mismatch")
        alive = h["alive"]
        require(type(alive) is bool, "invalid survival flag")
        before = integer(h["energy_before"], -(2**63), 2**63-1)
        require(energy is None or before == energy, "broken energy chain")
        energy = h["energy_after"]
        if alive:
            integer(energy, -(2**63), 2**63-1)
        else:
            require(energy is None, "fatal action has no next energy reading")
        rows.append([h[k] for k in COLUMNS])
    if req["trace"] and alive:
        require(len(rows) == w["ticks"] and w["alive"] > 0, "missing UID 1 decisions")
    return rows


def _register(req, rows, detached_rows):
    """Register two descriptive instruments. No independent replication claim."""
    tick, route = req["total_ticks"], "w32.d2." + req["backend"]
    method = sha256(Path(__file__).read_bytes()).hexdigest()
    plans, studies = {}, {}
    for key, outcomes, draws, controls, scope in (
        ("HIST-01", rows, [digest(req["gap_ticks"])], ["matched_state_zero"], "physical"),
        ("REV-01", {str(x["origin"]): x["contrasts"] for x in detached_rows},
         sorted(set(x["schedule_sha256"] for x in detached_rows)),
         ["unrelated", "reset"], "detached"),
    ):
        endpoints = {k: dict(range=[-1, 1] if key == "REV-01" else [0, 1], threshold=0, gap=.1)
                     for k in next(iter(outcomes.values()))}
        plans[key] = seal("evidence-plan", dict(
            scope=f"D2/{scope}/uid1", route=route, capability=key,
            protocol_sha256=digest([method, scope, req["states"], draws]),
            controls=controls, endpoints=endpoints))
        assignment = seal("evidence-assignment", dict(
            id=f"uid1/{key}", mode="characterization", tick=tick,
            plan_sha256=plans[key]["sha256"], origins=list(outcomes), schedules=draws))
        # The same field and the same founders across arms cannot establish
        # independence. No opportunity or sensitivity attestation is implied.
        checks = dict.fromkeys(evidence.CHECKS, False)
        checks.update(provenance=True, branch_identity=True, integrity=True,
                      route_supported=True, adequate_exposure=key == "REV-01")
        studies[key] = [seal("evidence-study", dict(
            assignment=assignment, checks=checks, controls=dict.fromkeys(controls, True),
            rows=outcomes))]
    return seal("profile-input", dict(study="D2/uid1", route=route, ticks=[tick], plans=plans,
                                     waves=[dict(tick=tick, studies=studies)]))


def assess(req, worlds):
    """Reduce only complete assignments. Return JSON suitable for a sealed report."""
    expected = [(o, arm) for o in req["origins"] for arm in req["arms"]]
    by_key = {(w["origin"], w["arm"]): w for w in worlds}
    require(len(worlds) == len(expected) and set(by_key) == set(expected), "assignment mismatch")
    assignments, genomes, rows, probes, cases = [], {}, {}, [], []
    for origin, arm in expected:
        w = by_key[origin, arm]
        integer(w["origin"], 1, 2**31-1)
        integer(w["ticks"], req["total_ticks"], req["total_ticks"])
        require(re.fullmatch(r"[a-f0-9]{64}", w["digest"]), "invalid world digest")
        summary = {k: integer(w[k], 0, 2**63-1) for k in ("alive", "births", "deaths", "mutations", "paid")}
        history = _history(req, w, genomes)
        assignments.append(dict(origin=origin, arm=arm, digest=w["digest"], **summary,
                                uid1=history, extinct=w["alive"] == 0))
        if arm == "active" and history:
            changed = [h["tick"] for h in w["history"] if h["action"] != h["masked_action"]]
            rows[str(origin)] = dict(action_change=len(changed)/len(history))
            cases.append(dict(origin=origin, changed=len(changed), decisions=len(history),
                              first_tick=changed[0] if changed else None, extinct=w["alive"] == 0))
            probes.append(detached(origin, genomes[origin], req["states"]))
    ranked = sorted(cases, key=lambda x: (-x["changed"], x["origin"]))
    candidate = ranked[0] if ranked and ranked[0]["changed"] else None
    result = dict(instrument="EIMF", version=VERSION, execution_authority=False,
                  provenance=dict(request_sha256=digest(req), worlds_sha256=digest(worlds),
                                  backend=req["backend"], source="native-producer-input"),
                  columns=COLUMNS, assignments=assignments, observed=len(cases), candidate=candidate,
                  counterevidence=[x for x in ranked if x != candidate],
                  genomes={str(k): v for k, v in genomes.items()}, assessment="NOT_ASSESSED",
                  scores=None,
                  detached=dict(protocol="T1", repeat=0, entry=0, gaps={k: list(v) for k, v in GAPS.items()},
                                mutation=False, reproduction=False, initial_state=0, basal_logits=0,
                                columns="arm positive change family state action target".split(), cases=probes))
    if rows:
        result["profile_input"] = _register(req, rows, probes)
        reduced = profile.reduce(result["profile_input"])
        result["assessment"] = reduced["waves"][0]["results"]
        # Exact cross-route comparison excludes route-specific identities.
        result["scores"] = {key: value["studies"][0]["endpoints"]
                            for key, value in result["assessment"].items()}
    else:
        result["reason"] = "trace_disabled" if not req["trace"] else "no_active_arm"
    return result
