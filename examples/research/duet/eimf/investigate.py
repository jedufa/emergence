"""Reconstruct the archived W32 mixed review draws in private controller copies."""

from ..autopilot.lifetime import persistence as p
from ..autopilot.lifetime.readout.probe import truncate
from ..autopilot.lifetime.reversal import native
from . import observation, stream
from .records import digest, encode, loads, require, unseal


_WITNESSES = {(57596, 1728834538, 160214), (57596, 1729823416, 162423)}


def _readout(model, state, magnitude=False):
    """Keep the seven archived base scores and the first-maximum tie break."""
    if magnitude:
        # Match lifetime/readout/probe.py, whose gene weights precede gain.
        scalar = [truncate(x * model.gain, 1023) for x in state]
        scores = [base + sum(s * (w // model.gain) for s, w in zip(scalar, weights, strict=True))
                  for base, weights in zip(model.base, model.motor, strict=True)]
    else:
        scores = list(model.score(state))
    best = native.winner(scores)
    return dict(scores=scores, winner=best,
                margin=scores[best] - max(scores[:best] + scores[best+1:]))


def _sham(model, prefix, history, future):
    """Round-trip the post-history state, then continue unchanged."""
    state = tuple(prefix)
    writing = []
    for x in history:
        state = model.step(state, x, False)
        writing.append(state)
    state = tuple(loads(encode(state)))
    result = {0: list(state)}
    for gap, x in enumerate(future, 1):
        state = model.step(state, x, False)
        if gap in p.GAPS:
            result[gap] = list(state)
    return writing, result


def _replay(cap):
    model = native.Model(cap)
    _, n, prefix, history, _, _ = p.decode(cap)
    altered = [history[1], *history[1:]]
    seq = p.SEQUENCES.index("bounded")
    future = p.inputs(cap, seq)
    first, a = _sham(model, prefix, history, future)
    second, b = _sham(model, prefix, altered, future)
    different_after = [i for i, (x, y) in enumerate(zip(first, second, strict=True), 1) if x != y]
    oracle = {}
    for row, _ in p.oracle(cap, seq):
        _, _, regime, gap = row[:4]
        states = [row[4:4+n], row[4+n:4+2*n]]
        outputs = [_readout(model, state) for state in states]
        adjustments = [s - b for out in outputs
                       for s, b in zip(out["scores"], model.base, strict=True)]
        require(row[4+2*n:] == [*adjustments, *(out["winner"] for out in outputs)],
                "historical readout mismatch")
        oracle[p.REGIMES[regime], gap] = states, outputs

    effects = []
    for gap in p.GAPS:
        states, outputs = oracle["self", gap]
        require(states == [a[gap], b[gap]], "sham changed an archived state")
        disabled, _ = oracle["diagonal-disabled", gap]
        reset, reset_outputs = oracle["both-reset", gap]
        require(reset[0] == reset[1], "residual difference after shared reset")
        require(gap < n or disabled[0] == disabled[1], "unexpected acyclic retention")
        magnitude = [_readout(model, state, magnitude=True) for state in states]
        effects.append(dict(
            gap=gap, hidden=states[0] != states[1],
            sign=list(map(native.sign, states[0])) != list(map(native.sign, states[1])),
            score=outputs[0]["scores"] != outputs[1]["scores"],
            action=outputs[0]["winner"] != outputs[1]["winner"],
            disabled_hidden=disabled[0] != disabled[1], reset_hidden=reset[0] != reset[1],
            magnitude_score=magnitude[0]["scores"] != magnitude[1]["scores"],
            magnitude_action=magnitude[0]["winner"] != magnitude[1]["winner"],
            factual_reset_score=outputs[0]["scores"] != reset_outputs[0]["scores"],
            factual_reset_action=outputs[0]["winner"] != reset_outputs[0]["winner"],
            factual_silence_score=outputs[0]["scores"] != model.base,
            factual_silence_action=outputs[0]["winner"] != native.winner(model.base)))

    # Keep every gap, including temporary losses and reappearances.
    different = {key: [e["gap"] for e in effects if e[key]] for key in effects[0] if key != "gap"}
    return dict(width=n, histories=[history, altered], exposed=bool(n) and history != altered,
                hidden_after_history_inputs=different_after, bounded_future_sha256=digest(future),
                difference_gaps=different,
                endpoint=dict(gap=gap, states=states, native=outputs, magnitude=magnitude,
                              silent_scores=model.base, reset=reset_outputs[0]))


def _review(identity, source):
    require(identity["origin"] == source["seed"], "wrong origin")
    capture = source["capture"]
    if capture is None:
        require(identity["uid"] is None and not source["sample_active"], "missing capture")
        return dict(identity, status="extinct")
    require(identity["uid"] == int(capture["agent"]) and source["sample_active"], "wrong UID")
    return dict(identity, status="sampled", **_replay(dict(capture, seed=str(identity["origin"]))))


def _wave(document):
    report = unseal(document, "observation.report")
    require(report["evidence_status"] == "pinned_archive", "archived investigation only")
    tick = report["wave"]["tick"]
    path = {2382: "unselected", 57596: "longitudinal"}[tick] + "/data/main.jsonl"
    require(report["source_sha256"] == observation.PINS[path], "wrong census digest")
    sources = {r["seed"]: r for r in map(loads, observation._read(path).splitlines())}
    draw = report["investigator"]["blind_draw"]
    cases = [_review(identity, sources[identity["origin"]]) for identity in draw]

    # Reveal reasons only after evaluating every case under the same protocol.
    index = {row["origin"]: (g["reason"], row) for g in report["review"] for row in g["cases"]}
    require(len(index) == len(draw), "draw size mismatch")
    for case in cases:
        reason, row = index.pop(case["origin"])
        case["reason"] = reason
        require(case["tick"] == tick and case["status"] == row["status"], "wrong sample status")
        if case["status"] == "sampled":
            require(case["exposed"] == row["exposed"] and all(
                (64 in case["difference_gaps"][k]) == row[k] for k in observation.EFFECTS),
                "paired replay disagrees with observation")
    sampled = [c for c in cases if c["status"] == "sampled"]
    counts = {k: sum(64 in c["difference_gaps"][k] for c in sampled)
              for k in sampled[0]["difference_gaps"]}
    strata = [{k: g[k] for k in ("reason", "population", "selected")} for g in report["review"]]
    return dict(tick=tick, assigned=report["wave"]["assigned"], report_sha256=document["sha256"],
                source_sha256=report["source_sha256"], draw_sha256=digest(draw),
                strata=strata, selected=len(draw), sampled=len(sampled),
                exposed=sum(c["exposed"] for c in sampled), endpoint_counts=counts, cases=cases)


def _witnesses(waves):
    return [c for w in waves for c in w["cases"] if c["reason"] == "hidden_only"]


def build():
    """Replay all selected cases. The only inputs are checked-in, pinned archives."""
    waves = [_wave(doc) for doc in stream.read(encode(x) for x in stream.archive())]
    require({(c["tick"], c["origin"], c["uid"]) for c in _witnesses(waves)} == _WITNESSES,
            "unexpected archival witness set")
    return dict(study=observation.ARCHIVE_STUDY, protocol=observation.PROTOCOL,
                gaps=list(p.GAPS), waves=waves, execution_authority=False, learning="NOT_ASSESSED",
                scope="Retrospective mixed draw. Fixed native scores and artificial common inputs. "
                      "No physical reachability, fitness, prevalence or learning inference.")


def markdown(result):
    lines = ["## W32 paired investigations", "", result["scope"], "",
             "The same replay ran for every available capture before joining the selection reasons. "
             "Draws include losses without replacement. Counts refer to origin samples.", "",
             "| Tick | Assigned | Draw | Captures | Exposed | Hidden | Sign | Score | Winner |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for wave in result["waves"]:
        values = [wave[k] for k in ("tick", "assigned", "selected", "sampled", "exposed")]
        values.extend(wave["endpoint_counts"][k] for k in ("hidden", "sign", "score", "action"))
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines.extend(["", "The second copy receives the adjacent reading in place of the oldest. "
                  "Exposed requires different readings and a nonempty "
                  "controller. The last four columns compare the pair after 64 common updates.", "",
                  "| Origin | UID | Hidden states at 64 | Native winner margins | "
                  "Magnitude scores differ | Magnitude winners differ |", "|---:|---:|---|---|---|---|"])
    for case in _witnesses(result["waves"]):
        endpoint = case["endpoint"]
        differences = case["difference_gaps"]
        margins = [o["margin"] for o in endpoint["native"]]
        lines.append(f"| {case['origin']} | {case['uid']} | {endpoint['states']} | {margins} | "
                     f"{64 in differences['magnitude_score']} | {64 in differences['magnitude_action']} |")
    lines.extend(["", "An unchanged state round-trip reproduced both arms at every recorded gap. "
                  "Shared reset and disabled self-links each eliminate the paired hidden effect "
                  "by gap 64. Where signs agree despite different states, the existing readout "
                  "discards the difference before score competition.", "",
                  "| Exposed origin | UID | History steps with different states | "
                  "Native winners | Magnitude winners | Silent winner |", "|---:|---:|---|---|---|---:|"])
    for wave in result["waves"]:
        for case in wave["cases"]:
            if case.get("exposed"):
                end = case["endpoint"]
                winners = [[x["winner"] for x in end[k]] for k in ("native", "magnitude")]
                lines.append(f"| {case['origin']} | {case['uid']} | {case['hidden_after_history_inputs']} "
                             f"| {winners[0]} | {winners[1]} | {native.winner(end['silent_scores'])} |")
    lines.extend(["", "History steps count from 1 through 7. Winner indices start at zero and "
                  "refer to gap 64. Compare within each pair to detect sensitivity to the older "
                  "reading. Both winners can move together under a different readout or silence."])
    return "\n".join(lines)
