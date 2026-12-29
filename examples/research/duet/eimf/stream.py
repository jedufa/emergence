"""Consume sealed, chronological W32 observations from a file or pipe. No dispatch."""

import re

from . import observation
from .records import digest, loads, record, require, seal, unseal


# A self-consistent envelope alone cannot establish that an external feed
# reproduces the historical observations. Bind that name to the exact archive.
_PLAN = "e548d0a1044fc4df336e4c30575d526875ba1469bb2a376ba4f5ee17704cbc2b"
_WAVES = {
    2382: "1b5a93d91b8609a9fbeb1bd902009de7b223c13574c581230a534049f1e8d84c",
    57596: "6decea3dc402f69bcaa6e4ce91d44af0b4efa56b4001f156219f5963116e8a1f",
}


def archive():
    """Yield the actual historical input documents. No future cases in the header."""
    plan = seal("observation.plan", dict(protocol=observation.PROTOCOL, **observation.archive_plan()))
    parent = plan["sha256"]
    require(parent == _PLAN, "historical observation plan changed")
    yield plan
    for tick, source, rows in observation.archive_waves():
        wave = seal("observation.wave", dict(tick=tick, parent_sha256=parent,
                                            source_sha256=observation.PINS[source], observations=rows))
        parent = wave["sha256"]
        require(parent == _WAVES[tick], "historical observation wave changed")
        yield wave


def _next_step(case):
    """Partition the recorded opportunity. Return one next question, never a causal verdict."""
    if case["status"] != "sampled":
        return case["status"], observation.FOLLOW_UP[case["status"]]
    if not case["nonempty"]:
        return "empty", "Check prior expression and structural mutation opportunities."
    if not case["distinct_oldest"]:
        return "same_input", "Find naturally distinct older readings under a fixed sampling rule."
    if not case["input_to_loop"]:
        return "input_path", "Locate missing edges between the energy input and a self-link."
    if not case["motor_path"]:
        return "output_path", "Inspect disconnected rows and weights common to all actions."
    if not case["hidden"]:
        return "retention", "Compare earlier paired gaps for convergence and clipping."
    if not case["score"]:
        return "hidden_only", observation.FOLLOW_UP["hidden_only"]
    if not case["action"]:
        return "score_only", observation.FOLLOW_UP["score_only"]
    return "choice", observation.FOLLOW_UP["choice"]


def _advise(study, tick, groups, prior):
    """Give the reviewer an unranked identity list separate from the annotated case notes."""
    cases = [case for group in groups for case in group["cases"]]
    cases.sort(key=lambda c: digest([study, tick, "blind", c["origin"]]))
    identities, notes = [], []
    for case in cases:
        key = case["origin"]
        identities.append(dict(origin=key, uid=case.get("uid"), tick=tick))
        old = prior.get(key)
        if old is None:
            comparison = "first_observation"
        elif old["status"] != "sampled" or case["status"] != "sampled":
            comparison = "unpaired"
        elif old["uid"] != case["uid"]:
            comparison = "different_individual"
        else:
            comparison = "same_uid"
        focus, question = _next_step(case)
        notes.append(dict(origin=key, comparison=comparison, focus=focus, suggested_review=question))
    return dict(blind_draw=identities, notes=notes)


def _document(lines, kind):
    line = next(lines, None)
    require(line is not None, f"incomplete observation stream, expected {kind}")
    try:
        document = loads(line)
    except RecursionError as exc:
        raise ValueError("invalid nesting in observation record") from exc
    return unseal(document, f"observation.{kind}"), document["sha256"]


def read(handle):
    """Keep the preceding wave and bounded W32 identity history to detect UID reuse."""
    lines = iter(handle)
    plan, plan_id = _document(lines, "plan")
    record(plan, "study protocol assignments ticks")
    require(plan["protocol"] == observation.PROTOCOL, "unsupported observation protocol")
    study = plan["study"]
    require(type(study) is str and study.strip(), "study identity required")
    archived = study == observation.ARCHIVE_STUDY
    require(not archived or plan_id == _PLAN, "historical observation plan mismatch")
    ticks, origins = plan["ticks"], plan["assignments"]
    require(type(ticks) is list and type(origins) is list, "expected tick and origin lists")
    require(observation._ids(ticks, "tick") == ticks, "absolute ticks must be increasing")
    observation._ids(origins, "origin")

    parent = plan_id
    prior = {}
    continuity = observation._Continuity()
    for i, tick in enumerate(ticks):
        wave, wave_id = _document(lines, "wave")
        record(wave, "tick parent_sha256 source_sha256 observations")
        require(wave["parent_sha256"] == parent, "broken observation chain")
        require(type(wave["tick"]) is int and wave["tick"] == tick, "unexpected observation tick")
        require(not archived or wave_id == _WAVES[tick], "historical observation mismatch")
        source = wave["source_sha256"]
        require(type(source) is str and re.fullmatch("[0-9a-f]{64}", source),
                "expected lowercase SHA-256 evidence reference")
        rows = wave["observations"]
        require(type(rows) is list and len(rows) == len(origins), "incomplete observation wave")
        require(all(type(row) is dict and row.get("origin") == origin and row.get("tick") == tick
                    for row, origin in zip(rows, origins)), "unexpected observation order")
        segment = observation.profile(study=study, assignments=origins, ticks=ticks[max(0, i-1):i+1],
                                      observations=[*prior.values(), *rows])
        for row in rows:
            continuity.observe(row)
        review = [g for g in segment["review"] if g["tick"] == tick]
        if i + 1 == len(ticks):
            require(next(lines, None) is None, "unexpected trailing observation")
        yield seal("observation.report", dict(
            study=study, protocol=plan["protocol"], plan_sha256=plan_id, wave_sha256=wave_id,
            source_sha256=source, completed_waves=i+1, planned_waves=len(ticks),
            evidence_status="pinned_archive" if archived else "external_source_unverified",
            wave=segment["waves"][-1], change=segment["changes"][0] if prior else None,
            review=review, investigator=_advise(study, tick, review, prior),
            learning=segment["learning"], scope=segment["scope"]))
        parent = wave_id
        prior = {row["origin"]: row for row in rows}
