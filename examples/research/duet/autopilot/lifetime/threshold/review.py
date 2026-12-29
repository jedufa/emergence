"""Project one EIMF brief into the existing Duet decision desk, without publishing."""

import html
import json
import re
import sys
from pathlib import PurePosixPath


def _desk():
    if __package__ == "lifetime.threshold":
        from desk import contract, render
    else:
        # desk.contract uses the historical autopilot-directory import of
        # reliability. Scope that name to the import and leave sys.path alone.
        from ... import reliability
        missing = object()
        previous = sys.modules.get("reliability", missing)
        try:
            sys.modules["reliability"] = reliability
            from ...desk import contract, render
        finally:
            if previous is missing:
                sys.modules.pop("reliability", None)
            else:
                sys.modules["reliability"] = previous
    return contract, render


contract, reader = _desk()
SCOPES = {
    "history": ("Historical observations", "CPU archive. The recorded observations bound this conclusion."),
    "controls": ("Diagnostic controls", "CPU controls. These comparisons cannot establish natural emergence."),
    "demo": ("Demonstration", "CPU demonstration. No inference about an evolving population."),
}
FIELDS = ("kind case_id title observation rival verdict limitation next_test stop change "
          "facts references arms ticks_per_arm selection").split()


def _text(value):
    contract.demand(type(value) is str and value.strip()
                    and all(c.isprintable() or c in "\t\n\r" for c in value),
                    "expected nonempty review text")
    return value


def _sources(references):
    contract.demand(type(references) is dict and references, "missing evidence references")
    sources = []
    for path, checksum in references.items():
        name = PurePosixPath(_text(path))
        contract.demand(name.parts and not name.is_absolute() and ".." not in name.parts
                        and str(name) == path and not any(c in path for c in "\\:`|\t\n\r"),
                        "expected relative evidence path")
        contract.demand(re.fullmatch("[0-9a-f]{64}", _text(checksum)), "invalid evidence digest")
        sources.append(dict(path=path, sha256=checksum))
    return sorted(sources, key=lambda source: source["path"])


def _case(brief):
    contract.demand(type(brief) is dict and set(brief) == set(FIELDS), "unexpected review fields")
    for key in FIELDS:
        if key not in ("arms", "ticks_per_arm", "facts", "references"):
            _text(brief[key])
    kind, ident = brief["kind"], brief["case_id"]
    contract.demand(kind in SCOPES and re.fullmatch("[a-z0-9][a-z0-9-]*", ident),
                    "invalid case kind or ID")
    category, context = SCOPES[kind]
    arms, ticks = brief["arms"], brief["ticks_per_arm"]
    contract.demand(type(arms) is list and len(arms) >= 2
                    and len({_text(arm).strip() for arm in arms}) == len(arms),
                    "expected distinct comparison arms")
    contract.demand(type(ticks) is int and ticks > 0, "positive tick ceiling required")
    facts = brief["facts"]
    contract.demand(type(facts) is dict and facts, "missing review facts")
    rows = [dict(label=_text(k), value=_text(v)) for k, v in facts.items()]
    chart = dict(type="facts", measure=category, rows=sorted(rows, key=lambda row: row["label"]),
                 hint="The selection rule and source digests accompany this case.")
    proposal = dict(operation="eimf_threshold_comparison", question=brief["next_test"],
                    arms=arms, groups=1, scope="matched comparison group", upper_ticks_per_arm=ticks,
                    change=brief["change"], stop=brief["stop"])
    return dict(id=ident, kind=kind, category=category, title=brief["title"], context=context,
                selection=brief["selection"], lead=brief["verdict"], observed=brief["observation"],
                counter=brief["limitation"], verdict=brief["verdict"],
                rivals=[brief["verdict"], brief["rival"]], proposal=proposal, chart=chart,
                sources=_sources(brief["references"]))


def _md(value):
    # Keep fact values and free text inside one paragraph or table cell.
    text = html.escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]#!|])", r"\\\1", text)


def _markdown(snapshot, case, estimate):
    plan = case["proposal"]
    lines = [
        "# " + _md(case["title"]), "", case["context"], "",
        f"Case `{case['id']}` · Revision `{snapshot['revision']}`", "",
        "## Observation", "", _md(case["observed"]), "",
        "| Measure | Value |", "|---|---|",
    ]
    for row in case["chart"]["rows"]:
        lines.append(f"| {_md(row['label'])} | {_md(row['value'])} |")
    lines.extend(["", "## Selection", "", _md(case["selection"]), "",
                  "## Current interpretation", "", _md(case["verdict"]), "",
                  "## Limitation", "", _md(case["counter"]), "",
                  "## Rival explanation", "", _md(case["rivals"][1]), "",
                  "## Proposed comparison", "", _md(plan["question"]), ""])
    lines.extend(f"{i}. {_md(arm)}" for i, arm in enumerate(plan["arms"], 1))
    lines.extend(["", f"One matched group includes {estimate['branches']} arms with up to "
                  f"{plan['upper_ticks_per_arm']:,} ticks per arm. The challenge ceiling is "
                  f"{estimate['challenge_tick_ceiling']:,} ticks. {estimate['exclusions']}", "",
                  "**Review only.** No work is scheduled. The comparison grants no execution authority.", "",
                  "### What would change the conclusion?", "", _md(plan["change"]), "",
                  "### Stop rule", "", _md(plan["stop"]), "",
                  "## Evidence", "", "| Relative path | SHA-256 |", "|---|---|"])
    lines.extend(f"| `{s['path']}` | `{s['sha256']}` |" for s in case["sources"])
    lines.extend(["", "Open [Investigator.html](Investigator.html) offline or inspect "
                  "[the casebook](book.json) with the Duet decision desk.", ""])
    return "\n".join(lines)


def render(brief):
    """Return deterministic publication bytes. The caller supplies verified evidence digests."""
    case = _case(brief)
    book = dict(version="emergence.casebook/1", title="EIMF threshold investigation",
                cohorts=[], cases=[case], scheduled=False, execution_authority=False)
    snapshot = dict(book=book, revision=contract.digest(book))
    # Validate exactly one proposed group against the desk's own budget rules.
    draft = contract.create(snapshot, case["id"], "propose", "Comparison preview", groups=1)
    estimate = contract.estimate(snapshot, draft)
    contract.demand(estimate["scheduled"] is False, "unexpected scheduling authority")
    return {
        "review/book.json": (json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n").encode(),
        "review/Investigator.html": reader.render(snapshot).encode(),
        "review/Review.md": _markdown(snapshot, case, estimate).encode(),
    }
