"""One reproducible development report from the detached readers."""
from hashlib import sha256
from pathlib import Path

from . import BASELINE, VERSION, diagnostics
from .records import digest, require


def build():
    sections = diagnostics.collect()
    diagnosis = diagnostics.diagnose(sections)
    path = Path(__file__).parent
    code = {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(path.glob("*.py"))}
    return dict(instrument="EIMF", version=VERSION, development_source=BASELINE,
                reader_sha256=code, diagnosis=diagnosis, sections=sections)


def markdown(result):
    sections = result["sections"]
    diagnosis = result["diagnosis"]
    t, c = sections["threshold"], sections["compensation"]
    n, m = t["native"], t["population"]
    panel = sections["realized"]["panel"]
    traces = sections["realized"]["opposite"]
    magnitude = next(x["counts"] for x in sections["readout"]["methods"] if x["method"] == "magnitude")
    blocked = m["entered"] - panel["bounds"].get("unresolved", 0)
    lines = [f"# Emergence Intelligence Measurement Framework {VERSION}", "",
             "## What the archive establishes", "",
             f"The W32 assessment found {n['middle_switched']} direct switches at the middle "
             f"scent among {n['pairs']:,} paired readouts. {n['qualified']} also preserved the "
             "two required anchors. The histories are artificial interventions on archived individuals.",
             "",
             f"Private motor scores move in steps of 96. For {t['spacing_excluded_subjects']} "
             f"of {m['entered']} entrants, the full scent contrast is at most that step. "
             f"Allowing for the motor weights and persistent row signs excludes this private "
             f"threshold shift for {blocked}/{m['entered']} entrants, even beyond the five "
             "observed stock settings. This bound assumes identical current inputs, fixed "
             "weights, no resets and positive energy at every surviving update.",
             "",
             f"Reading magnitude in place of sign increased score differences from "
             f"{n['score_changed']:,} to {magnitude['score_changed']:,}. Fewer winners changed "
             f"({magnitude['winner_changed']} versus {n['winner_changed']}). "
             f"In a separate four-subject pilot, {traces['later_private_difference']} of "
             f"{traces['later_choice']} later pairs after opposing harvests differed in private "
             f"state and {traces['later_motor_difference']} differed in its contribution to action scores.",
             "",
             "The [detached experiments](CHARACTERIZATION.md) compare informative feedback with "
             "controls. The [assay notes](LAB.md) separate first-probe performance from differences "
             "in the opportunity to answer.",
             "",
             "Learning and repeated adaptation remain unresolved. No campaign, qualification, "
             "fresh-origin replication or change in reproductive selection is implied.", "",
             diagnostics.markdown(diagnosis)]
    for name, module in diagnostics.READERS.items():
        lines.extend(["", module.markdown(sections[name]).strip()])
    lines.extend(["", "## Reproduction", "",
                  f"Historical development source `{BASELINE}`. From a checkout containing these "
                  "readers, run `python3 -BS -m examples.research.duet.eimf report`. "
                  "Use `report --json` for the evidence and exact case identities and `explore` "
                  "for an interactive HTML view. "
                  "Only the historical data shipped with the source tree is required.", "",
                  f"Reader set SHA-256 `{digest(result['reader_sha256'])}`.",
                  f"Full threshold grid SHA-256 `{c['source_pairs_sha256']}`.", "",
                  "| Section | SHA-256 of canonical payload |", "|---|---|"])
    lines += [f"| {name} | `{value}` |" for name, value in sorted(diagnosis["evidence_sha256"].items())]
    return "\n".join(lines)


def subject(origin):
    """Retrieve a subject by preassigned origin. An entry loss remains a loss."""
    report = diagnostics.build()
    cases = [s for s in report["subjects"] if s["origin"] == origin]
    require(len(cases) == 1, "origin is absent from the 126 frozen CPU entry snapshots")
    case = cases[0]
    return dict(**case, source=BASELINE, evidence_sha256=report["evidence_sha256"])


def subject_markdown(case):
    bound = case["positive_energy_bound"]
    lines = [f"## Origin {case['origin']}, UID {case['uid']}", "", case["scope"], "",
             ", ".join(case["limitations"]) or "No exclusion by this structural screen.", "",
             f"At matched present observations, the no-reset private bound gives "
             f"{bound['reason'].replace('_', ' ')}. The anchor interval has width "
             f"{bound['width']} for a gather minus rest scent slope of {bound['slope']}.", "",
             "| Stock | First exclusion |", "|---|---|"]
    lines += [f"| {stock} | {reason} |" for stock, reason in case["stock_bounds"].items()]
    lines += ["", f"Direct middle changes {case['counts']['middle_switched']}/{case['counts']['pairs']}. "
              f"Joint hits {case['counts']['qualified']}.",
              f"Assisted scent shifts yielding a pair {case['assisted_scent_offsets']}.", "",
              case["follow_up"], "", "Lifetime learning remains unresolved."]
    return "\n".join(lines)
