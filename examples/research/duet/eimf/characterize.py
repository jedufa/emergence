"""Cross the two detached instruments with both stocks and exposure modes."""
from . import lab
from .protocol import MODES, STOCKS, TASKS
from .records import digest, require


def contrasts(panel):
    """Integer contrasts per paired origin. Do not use independent-tick errors."""
    result = []
    for case in panel["panels"]:
        counts = case["counts"]
        a = counts["informative"]
        comparisons = {}
        for arm, pair in counts.items():
            if arm == "informative":
                continue
            effects = []
            for x, y in zip(a, pair, strict=True):
                require(x["scheduled"] == y["scheduled"] and x["middle"] == y["middle"],
                        "unequal scheduled denominators")
                effects.append(dict(
                    correct=x["correct"]-y["correct_on_informative_target"],
                    scheduled=x["scheduled"],
                    middle_correct=x["middle_correct"]-y["middle_on_informative_target"],
                    middle=x["middle"], anchors=x["anchor_correct"]-y["anchor_correct"],
                    first_probe=x["first_probe"]-y["first_probe"],
                    probes=panel["repeats"]*2,
                    intervention_net=x["entry_to_probe_end_net"]-y["entry_to_probe_end_net"],
                    future_net=x["continuation_net"]-y["continuation_net"]))
            comparisons[arm] = effects
        result.append(dict(origin=case["origin"], uid=case["uid"], comparisons=comparisons))
    return result


def build(*, repeats=8):
    runs = []
    for task in TASKS:
        for stock in STOCKS:
            for mode in MODES:
                panel = lab.build(task=task, stock=stock, mode=mode, repeats=repeats)
                paired = contrasts(panel)
                ids = [(r["origin"], r["uid"]) for r in paired]
                if not runs:
                    expected = ids
                require(ids == expected and len(set(ids)) == 126, "unpaired diagnostic backgrounds")
                runs.append(dict(task=task, stock=stock, mode=mode, panel_sha256=digest(panel),
                                 totals=panel["totals"], joint=panel["joint"], paired=paired))
    return dict(schema="eimf.detached.characterization.v1", assessed=len(expected),
                history=panel["history"], repeats=repeats, panels=runs, inputs=panel["inputs"],
                learning="INSUFFICIENT_EVIDENCE", limitations=panel["limitations"])


def markdown(r):
    lines = ["# Matched detached observations", "",
             f"{r['assessed']} archived entrants from {r['history']['assigned']} assignments. "
             f"Each entrant has {r['repeats']} schedule pairs per condition. "
             "All comparisons preserve the same subjects. Each column uses the informative target. "
             "Each paired screen requires at least 75% of the middle choices and anchors separately, "
             "with feedback before another middle opportunity, in all four windows. "
             "Repeated UIDs met the screen on at least six of eight paired schedules.",
             "", "## Both changes and both polarities", "",
             "| Task | Stock | Exposure | Pairs meeting screen | Repeated UIDs | "
             "Packet sampler pairs | Last middle pairs | Fixed threshold pairs |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for p in r["panels"]:
        j = p["joint"]
        repeated = j["informative"]["repeated"]
        den = r["assessed"]*r["repeats"]
        repeat = f"{repeated}/{r['assessed']}" if repeated is not None else "unassessed"
        lines.append(f"| {p['task']} | {p['stock']} | {p['mode']} | "
                     f"{j['informative']['pairs']}/{den} | {repeat} | "
                     f"{j['packet_sampler']['pairs']}/{den} | {j['last_middle']['pairs']}/{den} | "
                     f"{j['fixed']['pairs']}/{den} |")
    lines += ["", "## First decision on an identical future offer", "",
              "Each difference counts additional correct first choices after informative history. "
              "Exposure counts a delivered middle outcome followed by a live middle choice. "
              "Zero credit after exhaustion, including the first probe. All ledgers are synthetic.", "",
              "| Task | Stock | Exposure | Window | Feedback then choice | Probe correct | "
              "vs unrelated | vs omission | vs both resets | vs second reset |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    n = r["assessed"]*r["repeats"]*2
    for p in r["panels"]:
        for i, t in enumerate(p["totals"]["informative"]):
            extra = [t["first_probe"]-p["totals"][k][i]["first_probe"]
                     for k in ("unrelated", "omit_second", "reset", "reset_second")]
            lines.append(f"| {p['task']} | {p['stock']} | {p['mode']} | {i+1} | "
                         f"{t['exposed']}/{n} | {t['first_probe']}/{n} | " +
                         " | ".join(f"{v:+}" for v in extra) + " |")
    return "\n".join([*lines, "", "## Interpretation", "",
                      *["- " + item for item in r["limitations"]], "",
                      "See [the assay](LAB.md) for the controls and the first-probe breakdown "
                      "by availability, current energy and private state. Regenerate from "
                      "the repository root with "
                      f"`python3 -BS -m examples.research.duet.eimf characterize --repeats {r['repeats']}`.",
                      "", f"Canonical result SHA-256 `{digest(r)}`."])
