"""Explain delayed action differences on the original W32 Investigator draw."""
from collections import Counter

from ...autopilot.lifetime.reversal import native
from .. import captures, investigate
from ..records import digest, encode, require, seal, unseal
from .suffix import BUDGET, DEPTH, limits, search

KIND = "retrospect.explain"
INVESTIGATOR = "e9c1eb5c5dc8f1de348ec7cc4444965ba0574154a61d0cd57d9f4b4c4ff3052c"


def _score_probe(model, states):
    """Separate one-step diagnostic across the full unsigned actor domain."""
    first = None
    for x in range(1024):
        after = [model.step(h, x, False) for h in states]
        scores = [model.score(h) for h in after]
        if scores[0] != scores[1]:
            if first is None:
                first = x
            if all(v for h in after for v in h):
                return dict(domain=[0, 1023], first=first, nonzero=x, scores=list(map(list, scores)),
                            winners=list(map(native.winner, scores)))
    return dict(domain=[0, 1023], first=first, nonzero=None)


def _case(case, row, depth, budget):
    require(case["status"] == row["status"], "assignment status changed")
    result = {k: case[k] for k in ("tick", "origin", "uid", "status")}
    if case["status"] != "sampled":
        require(case["uid"] is None and "capture" not in row, "unexpected unobserved capture")
        return result
    cap = row["capture"]
    model = native.Model(cap)
    require(model.uid == case["uid"], "capture identity mismatch")
    history = case["histories"][0]
    require(list(map(int, cap["oldest_first"].split())) == history, "history mismatch")
    states = case["endpoint"]["states"]
    answer = search(model, states, range(history[-1] - 4, history[-1] + 5), depth, budget)
    for old, new in zip(case["endpoint"]["native"], answer["initial"], strict=True):
        require(old["scores"] == new["scores"] and old["winner"] == new["winner"], "readout drift")
    result.update(capture_sha256=digest(cap), gap=case["endpoint"]["gap"],
                  common_sha256=case["bounded_future_sha256"], histories=case["histories"],
                  exposed=case["exposed"], search=answer)
    if answer["status"] == "EXCLUDED_FIXED_WINNER":
        result["score_probe"] = _score_probe(model, states)
    return result


def build(depth=DEPTH, budget=BUDGET):
    """Reconstruct the original selection, keeping every loss and both waves."""
    limits(depth, budget)
    parent = seal("investigate", investigate.build())
    require(parent["sha256"] == INVESTIGATOR, "W32 Investigator record changed")
    source = unseal(parent, "investigate")
    # Use the raw export as a lookup only. Drawing on its new study ID would
    # select a different background sample.
    archive = iter(captures.archive())
    plan = next(archive)
    rows = list(archive)
    index = {(r["tick"], r["origin"]): r for r in rows}
    keys = {(tick, origin) for tick in plan["ticks"] for origin in plan["assignments"]}
    require(len(index) == len(rows) and index.keys() == keys, "archive assignment mismatch")
    waves = []
    for wave in source["waves"]:
        cases = [_case(c, index[wave["tick"], c["origin"]], depth, budget) for c in wave["cases"]]
        for result, case in zip(cases, wave["cases"], strict=True):
            result["reason"] = case["reason"]
        summary = {k: wave[k] for k in ("tick", "assigned", "selected", "sampled",
                                         "source_sha256", "draw_sha256")}
        waves.append(dict(summary, cases=cases))
    return dict(study=source["study"], protocol=source["protocol"], investigator_sha256=INVESTIGATOR,
                depth=depth, budget=budget, waves=waves, execution_authority=False, learning="NOT_ASSESSED",
                target="First unequal action after the paired gap, including the empty continuation.",
                intervention="Replace only the oldest reading by its neighbor, then share all future inputs.",
                scope="Retrospective CPU copies with fixed base scores. Each additional reading can be "
                      "any integer within four of the last recorded reading. No inference about physical "
                      "reachability, benefit, prevalence or learning.")


def verify(document):
    """Check integrity and rebuild every field against the local archive."""
    payload = unseal(document, KIND)
    expected = build(payload["depth"], payload["budget"])
    require(encode(payload) == encode(expected), "W32 explanation replay mismatch")
    return expected


def markdown(result):
    lines = ["## W32 delayed decisions", "", result["scope"], "", result["intervention"],
             result["target"], "", f"Search depth {result['depth']}, "
             f"at most {result['budget']} paired transitions per case.", ""]
    for wave in result["waves"]:
        counts = Counter(c["search"]["status"] if "search" in c else c["status"] for c in wave["cases"])
        lines.append(f"Tick {wave['tick']} • {wave['assigned']} assigned, {wave['selected']} selected, "
                     f"{wave['sampled']} sampled. " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
        lines.append("")
        for case in wave["cases"]:
            if "search" not in case or case["search"]["status"] == "EXCLUDED_IDENTICAL":
                continue
            answer = case["search"]
            inputs = answer["alphabet"]
            lines.append(f"### Origin {case['origin']}, UID {case['uid']}")
            lines.extend(["", f"Gap {case['gap']}, band {inputs[0]} through {inputs[-1]}."])
            if "witness" in answer:
                last, witness = answer["layers"][-1], answer["witness"]
                lines.append(f"First split at length {last['depth']}. "
                             f"{last['separated']} of {last['words']} words separate the winners.")
                lines.append(f"Example {witness['word']} gives winners "
                             f"{[r['winner'] for r in witness['final']]} in recorded then edited order.")
                for rule in answer["rules"]:
                    if "affine_at_horizon" in rule:
                        formula = rule["affine_at_horizon"]
                        lines.append(f"Row {rule['row']} ends at {formula['initial']} times its initial "
                                     f"value plus the readings weighted by {formula['inputs']} in order.")
            elif "certificate" in answer:
                cert = answer["certificate"]
                probe = case["score_probe"]
                lines.append(f"Action {cert['winner']} wins for every hidden state at these base scores.")
                if probe["nonzero"] is not None:
                    lines.append(f"A separate probe over 0 through 1023 separates scores "
                                 f"at reading {probe['nonzero']} with all coordinates nonzero.")
            else:
                last = answer["layers"][-1]
                lines.append(f"No split through length {last['depth']}. "
                             + ("Budget exhausted." if answer["status"] == "UNKNOWN" else "Horizon reached."))
            lines.append("")
    return "\n".join(lines)
