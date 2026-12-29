"""Recount the original isolated CPU stock copies from their compact receipts."""
from collections import Counter
from itertools import product

from ....eimf import history
from ..living import summary


STOCKS = history._STOCKS
ARMS = history._ARMS
_ROOT = "living/data/"
_RECEIPT = _ROOT + "results.json"
_PIN = "d165bcdfbf3ddfcd480979ec29086839045654a829d5a7d505c1c579ab37585b"


def _read_archive():
    pins = {_RECEIPT: _PIN}
    receipt = history._read(_RECEIPT, pins)
    for family, value in receipt["census"].items():
        pins[f"reversal/data/{family}.jsonl"] = value
    for name in ("origins.csv", "branches.csv", "summary.csv", "paired.csv"):
        pins[_ROOT + name] = receipt["sha256"][name]
    for path in pins.keys() & history._SHA256.keys():
        history._require(pins[path] == history._SHA256[path], "living and census pins disagree")

    families, _, sampled, cohort = history._cohort()
    origins = history._read(_ROOT + "origins.csv", pins)
    rows = history._read(_ROOT + "branches.csv", pins)
    history._require([o["seed"] for o in origins] == list(families), "historical assignment order")
    history._require(Counter(o["status"] for o in origins) == receipt["origins"]
                     and sum(r["ticks"] for r in rows) == receipt["native_decisions"]
                     and len(rows) == receipt["branches"], "stock receipt totals")
    copies = history._index(rows, ["stock", "arm", "seed", "polarity"],
                            product(STOCKS, ARMS, sampled, (-1, 1)))
    for stock, seed, polarity in product(STOCKS, sampled, (-1, 1)):
        sham = copies[stock, "sham", seed, polarity]
        history._require(dict(sham, arm="switch") == copies[stock, "switch", seed, polarity],
                         "historical sham differs from switch")

    # Reuse the stock study's ledger, window, per-subject and pairing laws.
    # Require exact agreement even for strata and stocks outside the chosen view.
    totals, paired = summary.summarize(origins, rows)
    history._require(totals == history._read(_ROOT + "summary.csv", pins), "stock summary drift")
    history._require(paired == history._read(_ROOT + "paired.csv", pins), "stock pairing drift")
    return pins, cohort, origins, copies, totals, paired


def _arm(row, rows):
    history._require(len(rows) == row["copies"], "window copy denominator")
    windows = []
    for i, phase in enumerate(("entry", "first", "second")):
        counts = {k: row[f"{k}{i}"] for k in
                  ("live", "correct", "rest", "gather", "positive", "negative", "both")}
        windows.append(dict(
            phase=phase, scheduled=row["scheduled_per_window"], **counts,
            live_copies=sum(r[f"live{i}"] > 0 for r in rows),
            gathering_copies=sum(r[f"gather{i}"] > 0 for r in rows),
            feedback_copies=sum(r[f"positive{i}"] + r[f"negative{i}"] > 0 for r in rows),
            both_signs_copies=sum(min(r[f"positive{i}"], r[f"negative{i}"]) > 0 for r in rows)))
    return dict(row, windows=windows)


def _origin(subject, stock, copies, tick):
    seed = subject["seed"]
    if subject["status"] == "lost":
        return dict(family=subject["family"], seed=seed, status="lost", uid=None,
                    window_ticks=[], copies=[])
    branches = []
    for arm, polarity in product(ARMS, (-1, 1)):
        row = copies[stock, arm, seed, polarity]
        # Retain exact per-window and full-schedule counts. Exploratory scent
        # counterfactuals are separate measurements from this stock comparison.
        record = {k: v for k, v in row.items()
                  if k not in ("seed", "uid", "stock") and not k.startswith("scent_")}
        branches.append(dict(record, **summary.flags(row, subject)))
    starts = [tick, tick + subject["first"], tick + subject["second"]]
    return dict(subject, window_ticks=starts, copies=branches)


def build(stock="8"):
    """Return one stock's dependent copies with the complete original census."""
    history._require(stock in STOCKS, "unsupported archived stock")
    pins, cohort, origins, copies, totals, paired = _read_archive()
    subjects = {o["seed"]: o for o in origins}
    groups = {arm: [] for arm in ARMS}
    for r in copies.values():
        if r["stock"] == stock:
            groups[r["arm"]].append(r)
    arms, strata = {}, {}
    for row in totals:
        if row["stock"] != stock:
            continue
        scope, arm = row["scope"], row["arm"]
        if scope == "all":
            arms[arm] = _arm(row, groups[arm])
        else:
            rows = [r for r in groups[arm] if any(subjects[r["seed"]][k] == scope
                                                 for k in ("family", "energy_band"))]
            strata[scope] = _arm(row, rows)
    return dict(
        schema="eimf.cpu.stock-archive.v1", track="cpu", stock=stock,
        phase="development", execution_authority=False, source_sha256=pins,
        cohort=cohort, switch=arms.pop("switch"), controls=arms, switch_strata=strata,
        paired_vs_abundant=next((r for r in paired if r["stock"] == stock), None),
        origins=[_origin(o, stock, copies, cohort["entry_tick"]) for o in origins],
        limitations=[
            "Historical CPU counters only. No native replay, new living threshold trial or GPU result.",
            "Use seed and UID together. Early losses have no copies. Each sampled UID has two "
            "dependent polarities per arm, including zero-exposure copies after entry loss.",
            "Exposed means present at entry. Completion counts a fatal final decision. "
            "Complete without harvest means no gathering over the entire schedule.",
            "Windows 0, 1 and 2 cover 16 scheduled choices at entry and after each nominal change. "
            "Missing choices after death score zero. Correctness follows each arm's own food signs.",
            "Positive and negative count harvests followed by a surviving update. The window field "
            "both counts copies that rested and gathered. Complete both signs requires both actions "
            "and both surviving signs in each post-change window. Window counts alone cannot "
            "establish a later opportunity or use of feedback.",
            "Energy and actions cover all live choices. Death causes can overlap. Paired gains "
            "are fixed-stock only and losses abundant only. Strata overlap across grouping factors.",
            "No independent replication or learning verdict follows from exposure or survival.",
        ])
