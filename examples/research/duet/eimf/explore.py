"""Render a self-contained offline explorer for the archived threshold panel."""
from html import escape
from pathlib import Path

from . import report
from .records import digest, encode, require


def render():
    """Only compiled-in historical readers supply values to the local viewer."""
    return _document(report.build())


def _document(summary):
    diagnosis = summary["diagnosis"]
    sections = summary["sections"]
    methods = sections["readout"]["methods"]
    subjects = diagnosis["subjects"]
    reasons = {s["origin"]: s["positive_energy_bound"] for s in subjects}
    rows = []
    for case in subjects:
        key = case["origin"]
        bound = reasons[key]
        rows.append(dict(seed=key, uid=case["uid"], follow=case["follow_up"],
                         offsets=case["assisted_scent_offsets"],
                         bound=bound["reason"], width=bound["width"], slope=bound["slope"],
                         step=bound["minimum_step_after_invariants"], outcomes=[]))
    for method in methods:
        index = {x["seed"]: x for x in method["per_origin"]}
        require(index.keys() == reasons.keys(), "incomplete readout coverage")
        for r in rows:
            x = index[r["seed"]]
            r["outcomes"].append([x[k] for k in (
                "pairs", "state_changed", "score_changed", "winner_changed", "middle_switched", "qualified")])
    require([m["method"] for m in methods] == ["sign", "mixed64", "mixed32", "magnitude", "exact"],
            "unsupported readout set")
    curves = sections["selection"]["rules"]
    data = dict(rows=rows,
                paths={k: [[p["attempts"], p["probability"]] for p in v["curve"]]
                       for k, v in curves.items()})
    details = []
    for i, stage in enumerate(diagnosis["stages"], 1):
        details.append(
            f'<details><summary><span>{i:02} · {escape(stage["stage"])}</span>'
            f'<small>{escape(stage["status"].lower())}</small></summary>'
            f'<p>{escape(stage["finding"])}</p>'
            f'<p><b>Next investigation</b> &nbsp; {escape(stage["next_investigation"])}</p></details>')
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    return (template.replace("<!--FINDINGS-->", "\n".join(details))
            .replace("<!--VERSION-->", escape(summary["version"]))
            .replace("<!--SOURCE-->", escape(summary["development_source"]))
            .replace("<!--DIGEST-->", digest(diagnosis["evidence_sha256"]))
            .replace("/*DATA*/null", encode(data).decode("ascii").replace("<", "\\u003c")))
