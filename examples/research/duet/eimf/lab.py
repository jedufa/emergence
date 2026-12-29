"""Detached choice and exposure diagnostics. No world stepping or live claims."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from ..autopilot.lifetime.needs import run as needs
from ..autopilot.lifetime.reversal import native
from .accessibility import ENTRY_SHA
from .protocol import ARMS, MODES, STOCKS, TASKS, schedule
from .records import digest, integer, require

EXPOSURES = {
    "controlled": "forced middle harvest with a depletable balance",
    "autonomous": "chosen actions with a depletable balance",
    "replay_forced": "forced middle harvest and an artificial signed input",
    "replay_choice": "chosen actions and an artificial signed input",
}


@dataclass(frozen=True)
class State:
    energy: int
    private: tuple
    # The explicitly supplied sampling policy checks the middle again
    # after two skipped opportunities. Never available to native decisions.
    wait: int = 0
    last_bad: bool = False
    sample_at: int = 0
    adverse_anchor: bool = False
    ledger: int = 0


class Readout:
    def __init__(self, archive, entry, stock):
        person = entry["person"]
        self.initial = State(person["energy"], tuple(person["hidden"]))
        self.uid, self.origin = person["uid"], entry["seed"]
        self.uptake, self.move = person["uptake"], person["movement"]
        context = entry["first"][stock]
        self.fee = context["fee"]
        self.model = native.Model(archive["capture"])
        self.policy = person["policy"]
        self.features = context["features"]
        self.model.base = [0]*7
        self.model.lookup.clear()
        self.base = needs.dot(self.policy, self.features, [0]*7)
        require(self.uid == self.model.uid and self.scores(self.initial, self.features[8])
                == tuple(context["scores"]), "factual action scores do not reconstruct")

    def scores(self, state, cue):
        # All other native feature bins (including age and parity) are
        # clamped at entry. The current score uses the pre-upkeep energy.
        de = needs.e.clip(state.energy//8-16) - self.features[1]
        dc = cue - self.features[8]
        private = self.model.score(state.private)
        return tuple(self.base[i] + de*self.policy[16*i+1] + dc*self.policy[16*i+8] + private[i]
                     for i in range(7))

    def advance(self, state, offer, mode, strategy):
        if state.energy <= 0:
            return state, dict(action=None, executed=None, update=False, net=0, scores=None,
                               private_input=None)
        scores = None
        if strategy == "archived":
            scores = self.scores(state, offer.cue)
            action = native.winner(scores)
        elif strategy == "always_rest":
            action = 0
        elif strategy == "always_gather":
            action = 5
        elif strategy == "fixed":
            action = 5 if offer.cue >= 0 else 0
        elif strategy == "energy":
            action = 5 if offer.cue > 0 or offer.middle and state.energy >= self.initial.energy else 0
        elif strategy == "timer":
            action = 5 if offer.cue > 0 or offer.middle and (offer.tick//8) % 2 == 0 else 0
        elif strategy == "supplied_sampler":
            action = 5 if offer.cue > 0 or offer.middle and state.wait == 0 else 0
        elif strategy == "packet_sampler":
            action = 5 if offer.cue > 0 or offer.middle and offer.tick >= state.sample_at else 0
        elif strategy == "last_middle":
            # With repeated imposed feedback, the last outcome alone can
            # meet the window criterion. This policy never retries by itself.
            action = 5 if offer.cue > 0 or offer.middle and not state.last_bad else 0
        elif strategy == "anchors_only":
            # A T2 shortcut. A harmful high anchor identifies a profitable
            # middle in this packet, even without observing a middle outcome.
            action = 5 if offer.cue > 0 or offer.middle and offer.tick % 8 and state.adverse_anchor else 0
        else:
            raise ValueError("unregistered strategy")
        # No information about the offered outcome reaches the decision.
        forced = mode in ("controlled", "replay_forced")
        executed = 5 if forced and offer.middle else action
        intake = (self.uptake if offer.good else -self.uptake) if executed == 5 else 0
        net = intake - self.fee - int(executed != 0) - self.move*int(1 <= executed <= 4)
        # Replay separates an imposed input from the ledger. It changes
        # both feedback encoding and exposure. It cannot estimate a price effect.
        replay = mode.startswith("replay_")
        after = state.energy if replay else state.energy + net
        reading = 64 + intake if replay else after
        private = state.private
        wait, sample_at, last_bad = state.wait, state.sample_at, state.last_bad
        adverse = state.adverse_anchor if offer.tick % 8 else False
        if after > 0:
            if strategy == "archived":
                private = self.model.step(private, reading, False)
            if strategy == "supplied_sampler" and offer.middle:
                wait = (2 if net < 0 else 0) if executed == 5 else max(0, wait-1)
            if strategy == "packet_sampler" and offer.middle and action == 5:
                # This diagnostic rival knows the eight-tick packet grid
                # and the minimum phase length. It sees no actual change times.
                # Forced harvests during its waiting period cannot shorten
                # the wait. The sampling clock tracks voluntary attempts.
                if net < 0:
                    sample_at = offer.tick - offer.tick % 8 + (8 if last_bad else 16)
                last_bad = net < 0
            if strategy == "last_middle" and offer.middle and executed == 5:
                last_bad = net < 0
            if strategy == "anchors_only" and offer.cue > 0 and net < 0:
                adverse = True
        return State(after, private, wait, last_bad, sample_at, adverse, state.ledger+net), dict(
            action=action, executed=executed, update=after > 0, net=net, scores=scores,
            private_input=reading if after > 0 and strategy == "archived" else None)


def subjects(stock):
    require(stock in STOCKS, "unsupported stock")
    raw = (needs.DATA/"entries.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == ENTRY_SHA, "unknown subject archive")
    for archive, line in zip(needs.n.assignments()[1], raw.splitlines(), strict=True):
        entry = json.loads(line)
        require(entry["seed"] == archive["seed"], "misaligned entry")
        if entry["person"]:
            person = entry["person"]
            needs.memory(archive, person)
            yield Readout(archive, entry, stock)


def _window(rows, reference):
    counts = Counter(scheduled=len(rows))
    received = False
    for (offer, step, _), (target, _, _) in zip(rows, reference, strict=True):
        require((offer.tick, offer.cue) == (target.tick, target.cue), "window alignment")
        counts["live"] += step["action"] is not None
        counts["net"] += step["net"]
        hit = step["action"] == offer.target
        counts["correct"] += hit
        counts["correct_on_informative_target"] += step["action"] == target.target
        if offer.middle:
            counts["middle"] += 1
            counts["middle_correct"] += hit
            counts["middle_on_informative_target"] += step["action"] == target.target
            counts["middle_gathered"] += step["action"] == 5
            if received and step["action"] is not None:
                counts["after_feedback"] += 1
            if step["executed"] == 5 and step["update"]:
                received = True
                counts["positive" if offer.good else "negative"] += 1
        else:
            counts["anchor"] += 1
            counts["anchor_correct"] += hit
    counts["exposed"] = int(bool(counts["after_feedback"]))
    counts["alive"] = int(rows[-1][2].energy > 0)
    return counts


def _trace(actor, plan, positive, mode, strategy, arm):
    state = actor.initial
    rows = []
    for offer in plan.offers(positive, arm):
        if offer.tick in plan.changes and state.energy > 0:
            if arm == "reset" or (arm == "reset_second" and offer.tick == plan.changes[1]):
                state = replace(state, private=(0,)*len(state.private))
            if arm == "sham":
                state = replace(state, private=tuple(list(state.private)))
        state, step = actor.advance(state, offer, mode, strategy)
        rows.append((offer, step, state))
    return rows


def _measure(actor, plan, positive, mode, strategy, rows, reference):
    windows = []
    for i, start in enumerate(plan.changes):
        offset = start-plan.entry
        block = rows[offset:offset+16]
        result = _window(block, reference[offset:offset+16])
        result["final_middle_correct"] = _window(block[8:], reference[offset+8:offset+16])["middle_correct"]
        # These probes are disposable. Both histories now receive identical
        # opportunities. Only the first answer precedes all new feedback.
        branch = block[-1][2]
        probes = []
        for offer in plan.probes(i, positive):
            probe_mode = "replay_choice" if mode.startswith("replay_") else "autonomous"
            branch, step = actor.advance(branch, offer, probe_mode, strategy)
            probes.append((offer, step, branch))
        result["first_probe"] = int(probes[0][1]["action"] == probes[0][0].target)
        result["probe_alive"] = int(probes[0][1]["action"] is not None)
        result["continuation_net"] = _window(probes, probes)["net"]
        result["entry_to_probe_end_net"] = branch.ledger
        windows.append(result)
    return windows


RIVALS = ("always_rest", "always_gather", "fixed", "energy", "timer", "anchors_only",
          "supplied_sampler", "packet_sampler", "last_middle")
KEYS = ("scheduled live net correct middle middle_correct middle_gathered after_feedback "
        "positive negative anchor anchor_correct exposed alive final_middle_correct "
        "first_probe probe_alive continuation_net entry_to_probe_end_net "
        "correct_on_informative_target middle_on_informative_target").split()


def _events(rows):
    return [dict(tick=o.tick, cue=o.cue, target=o.target, good=o.good, **step,
                 after=state.energy, private=state.private) for o, step, state in rows]


def _panel(actor, task, mode, repeats, details):
    totals = {k: [Counter(), Counter()] for k in (*ARMS, *RIVALS)}
    joint = {k: [] for k in totals}
    trials = []
    scheduled = []
    for repeat in range(repeats):
        plan = schedule(task, actor.origin, repeat)
        scheduled.append(plan.changes)
        passes = dict.fromkeys(totals, True)
        for positive in (True, False):
            reference = _trace(actor, plan, positive, mode, "archived", "informative")
            for key, counts in totals.items():
                strategy = "archived" if key in ARMS else key
                arm = key if key in ARMS else "informative"
                rows = (reference if key == "informative" else
                        _trace(actor, plan, positive, mode, strategy, arm))
                if key == "sham":
                    require(rows == reference, "sham changed behavior")
                if key in ("omit_second", "delay_second", "reset_second"):
                    n = plan.changes[1]-plan.entry
                    require(rows[:n] == reference[:n], "second fork prefix drift")
                windows = _measure(actor, plan, positive, mode, strategy, rows, reference)
                for acc, window in zip(counts, windows, strict=True):
                    acc.update(window)
                    # Every scheduled choice counts, including those after
                    # exhaustion. The sampler must have experienced an outcome
                    # before at least one later live middle opportunity.
                    passes[key] &= bool(window["exposed"]
                                        and 4*window["middle_correct"] >= 3*window["middle"]
                                        and 4*window["anchor_correct"] >= 3*window["anchor"])
                if details:
                    trials.append(dict(repeat=repeat, polarity="ABA" if positive else "BAB",
                                       arm=arm, strategy=strategy, events=_events(rows),
                                       windows=[{k: row[k] for k in KEYS} for row in windows]))
        for key in joint:
            joint[key].append(passes[key])
    result = dict(origin=actor.origin, uid=actor.uid, changes=scheduled, joint=joint,
                  counts={k: [{f: row[f] for f in KEYS} for row in pair]
                          for k, pair in totals.items()})
    if details:
        result["trials"] = trials
    return result


def build(*, origin=None, task="T1", mode="autonomous", stock="32", repeats=1, details=False):
    """Produce an offline characterization. No cross-study or confirmation verdict."""
    require(task in TASKS and mode in MODES and stock in STOCKS, "unsupported lab request")
    require(not details or origin is not None, "detailed traces require a single origin")
    integer(repeats, 1, 8)
    if origin is not None:
        integer(origin, 0, 2**32-1)
    panels = [_panel(actor, task, mode, repeats, details) for actor in subjects(stock)
              if origin is None or actor.origin == origin]
    require(len(panels) == (126 if origin is None else 1), "unknown or incomplete entrant panel")
    totals = {key: [{k: sum(p["counts"][key][i][k] for p in panels) for k in KEYS}
                    for i in range(2)] for key in panels[0]["counts"]}
    joint = {key: dict(pairs=sum(sum(p["joint"][key]) for p in panels),
                       repeated=(sum(sum(p["joint"][key]) >= 6 for p in panels)
                                 if repeats == 8 else None)) for key in totals}
    return dict(schema="eimf.detached.threshold.v1", task=task, mode=mode, stock=stock,
                exposure=EXPOSURES[mode],
                repeats=repeats, history=dict(assigned=512, sampled=128, entrants=126),
                assessed=len(panels), copies_per_arm=2*repeats*len(panels),
                inputs=dict(entries_sha256=ENTRY_SHA, census_sha256=needs.n.PIN),
                totals=totals, panels=panels, joint=joint, totals_sha256=digest(totals),
                learning="INSUFFICIENT_EVIDENCE", execution_authority=False,
                limitations=["Frozen non-energy, non-scent inputs. Fixed entry upkeep, no terrain "
                             "surcharge, aging, health changes, movement through space or reproduction.",
                             "Accuracy scores the proposed action. The intervention ledger bills the "
                             "executed action under each history's own payoffs. Only the four-offer "
                             "continuation has common payoffs. No ecological or learning verdict.",
                             "Reset clears private state at both switches. Reset_second clears only "
                             "at the second switch after a shared prefix.",
                             "Replay freezes visible energy, removes exhaustion and feeds 64 plus actual "
                             "signed intake to private state. This changes encoding as well as exposure.",
                             "T2 balances offered signs per packet. Anchors are probabilistic. "
                             "Realized costs, selected samples and cue-specific returns can differ. "
                             "Anchor feedback itself can identify the regime.",
                             "Window scores use each arm's assigned rule, including the original hidden "
                             "target in the unrelated arm. Nominal window times remain fixed. "
                             "Shared probes always use the informative target, including after omitted "
                             "or delayed changes. Differences may be mediated by the energy ledger.",
                             "The supplied sampler waits two middle offers and is too slow to serve "
                             "as an autonomous positive control. The packet sampler is timing-assisted."])


def markdown(r):
    lines = [f"## {r['task']} detached choices at stock {r['stock']} ({r['mode']})", "",
             f"{r['assessed']} archived entrants, {r['repeats']} schedule pairs per entrant, "
             f"{r['copies_per_arm']} copies per arm. Exposure uses {r['exposure']}.", "",
             "| Arm or policy | Window | Middle correct | Middle on informative target | Anchor correct | Feedback then opportunity | "
             "First shared probe correct | Intervention ledger |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, windows in r["totals"].items():
        for i, w in enumerate(windows):
            lines.append(f"| {key} | {i+1} | {w['middle_correct']}/{w['middle']} | "
                         f"{w['middle_on_informative_target']}/{w['middle']} | "
                         f"{w['anchor_correct']}/{w['anchor']} | {w['exposed']}/{r['copies_per_arm']} | "
                         f"{w['first_probe']}/{r['copies_per_arm']} | {w['net']} |")
    joint = r["joint"]["informative"]
    lines += ["", f"Both changes in both polarities met the exposure and 75% accuracy screen "
              f"in {joint['pairs']}/{r['assessed']*r['repeats']} informative schedule pairs."]
    if joint["repeated"] is not None:
        lines += [f"{joint['repeated']}/{r['assessed']} entrants met it on at least six pairs."]
    return "\n".join([*lines, "", *r["limitations"]])
