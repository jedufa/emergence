"""Selected CPU D5 evidence. Keep pedigree, transmitted copies and utility distinct."""
from collections import Counter
from itertools import product

from . import BASELINE
from .history import _index, _read, _require


_TX = "transmission/data/"
_CHOICES = "inheritance/data/"
_ANCHORS = {
    "ancestry/worlds.csv": "bde8ddca836e11ef52fcebbbef22c0f211d921979cc067e2c831139170ac71aa",
    _TX+"results.json": "a1e0eae637db05c84303d6e08c8528e65dce485091c9e5511dabd80ab8cface0",
    _CHOICES+"summary.json": "68959ccbad4171340b65555bf58c33673a3b277ea235301f82bc0cf50184c56e",
    _CHOICES+"payoffs.csv": "6326292880bcf6002e80e332473ee26105599a5444cb148d127bf179f996ea0d",
    _CHOICES+"last.json": "f85f8d0751509c8f8f524a3b615521aca0bc9940c1e4e7723c09800aca864c35",
}


def _donations(receipt):
    """Trace physical donor sides before comparing the unordered sequence pairs."""
    strands, inherited = {}, {}
    for uid, left, right in receipt["entry"]:
        inherited[uid] = (2*uid, 2*uid+1)
        strands[2*uid], strands[2*uid+1] = left, right
    original = {tuple(sorted((left, right))) for _, left, right in receipt["entry"]}
    for child, (a, b) in enumerate(receipt["donors"], receipt["first_child"]):
        _require(a//2 != b//2 and a//2 in inherited and b//2 in inherited and
                 child not in inherited, "unknown or reused donor")
        inherited[child] = (inherited[a//2][a % 2], inherited[b//2][b % 2])
    labels = {uid: inherited[uid] for uid in receipt["last"]}
    copies = {side for pair in labels.values() for side in pair}
    pairs = {uid: tuple(sorted(strands[k] for k in pair)) for uid, pair in labels.items()}
    return original, pairs, copies


def _transmission(pins, survivor):
    stages = _read("ancestry/worlds.csv", pins)
    seeds = sorted(r["seed"] for r in stages if r["cohort"] == "founders")
    index = {(r["seed"], r["cohort"]): r for r in stages}
    summary = _index(_read(_TX+"worlds.csv", pins), ["seed", "cohort"],
                     product(seeds, ("entry", "births", "last")))
    worlds = []
    endpoint = None
    for seed in seeds:
        r = _read(f"{_TX}{seed}.json", pins)
        at_entry = index.get((seed, "entry"))
        survived = (seed, "endpoint") in index
        last = index[seed, "endpoint" if survived else "last"]
        births, end = summary[seed, "births"], summary[seed, "last"]
        _require(seed == r["seed"] and survived == bool(end["survived"]) and
                 survived == (seed == survivor), "transmission cohort identity")
        _require(len(r["entry"]) == summary[seed, "entry"]["members"] ==
                 (at_entry["live"] if at_entry else 0), "entry count")
        _require(len(r["donors"]) == births["members"], "birth count")
        if at_entry:
            _require(at_entry["tick"] == 57600 and
                     at_entry["point_changes"] == last["point_changes"] and
                     at_entry["mutation_enabled"] == last["mutation_enabled"],
                     "mutation freeze")
        original, pairs, copies = _donations(r)
        _require(len(copies) == end["copies"] and len(pairs) == end["members"] ==
                 (last["live"] if at_entry else 0), "transmission endpoint")
        new = sum(pair not in original for pair in pairs.values())
        _require(new == end["members_new_pair"], "new pairs at endpoint")
        worlds.append(dict(seed=seed, entered=bool(at_entry), survived=survived,
                           last_live_tick=last["tick"], frozen_births=len(r["donors"]),
                           births_with_new_response=births["members_new_response"],
                           retained_copies=len(copies), last_new_pairs=new))
        if survived:
            _require(last["tick"] == 72000, "wrong final tick")
            endpoint = dict(seed=seed, tick=last["tick"], entry_copies=2*len(r["entry"]),
                            retained_copies=len(copies), donors=len({side//2 for side in copies}),
                            members=len(pairs), recombined=new, unique_pairs=len(set(pairs.values())),
                            new_responses=end["members_new_response"],
                            entry_depth=[at_entry["short_p50"], at_entry["long_p50"]],
                            endpoint_depth=[last["short_p50"], last["long_p50"]])
            capture = (r, original, pairs)
    _require(endpoint is not None, "missing survivor receipt")
    lost = [w for w in worlds if w["entered"] and not w["survived"]]
    cohort = dict(selected=len(worlds), entrants=sum(w["entered"] for w in worlds),
                  survived=sum(w["survived"] for w in worlds),
                  frozen_births=sum(w["frozen_births"] for w in worlds),
                  lost_with_new_response=sum(w["births_with_new_response"] > 0 for w in lost))
    return cohort, worlds, endpoint, capture


def _choices(pins, endpoint, receipt, original, pairs):
    """Count first mismatches from archived winner histories. Zero means no disagreement."""
    uids = sorted(pairs)
    rows = _index(_read(_CHOICES+"individuals.csv", pins), ["uid"], product(uids))
    order = [row[0] for row in receipt["entry"]]
    lines = (line for i in range(1, 7) for line in _read(f"{_CHOICES}choices-{i}.txt", pins))
    matches = _read(_CHOICES+"matches.txt", pins)
    cases, totals = {}, Counter()
    for uid, line, match in zip(uids, lines, matches, strict=True):
        person, age, *trace = map(int, line.split())
        key, silent, *diff = map(int, match.split())
        row = rows[uid,]
        _require(person == key == uid and len(trace) == age*9 and row["age"] == age and
                 len(diff) == len(order) and all(0 <= v <= age for v in diff),
                 "descendant action history")
        _require((pairs[uid] in original) == bool(row["present"]) and
                 row["matching"] == diff.count(0) and row["silence"] == silent,
                 "entry comparison")
        at16 = sum(x == 0 or x > 16 for x in diff) if age >= 16 else None
        _require(row["match16"] == ("" if at16 is None else at16), "short-horizon comparison")
        position = max(diff) if all(diff) else 0
        _require(row["first_no_match"] == position, "first separation")
        totals.update(choices=age, no_choices=age == 0, exposed_at_16=age >= 16,
                      unmatched_at_16=at16 == 0, silence_diverged=silent > 0)
        if position:
            _require(not row["present"], "identical pair lost its own comparison")
            start = (position-1)*9
            cases[uid] = dict(choice=position, tick=endpoint["tick"]-age+position-1,
                              action=trace[start], energy_after=trace[start+1],
                              rivals=[k for k, x in zip(order, diff, strict=True) if x == position])
    endpoint.update(totals)
    endpoint.update(unmatched=len(cases), unmatched_pairs=len({pairs[k] for k in cases}),
                    entry_comparisons=len(order)*len(uids))
    return cases


def _payoff(pins, cases):
    rows = _index(_read(_CHOICES+"payoffs.csv", pins), ["uid", "alternative"],
                  product(cases, (0, 1)))
    last = _index(_read(_CHOICES+"last.json", pins), ["uid"], product(cases))
    ledger = []
    for uid, c in cases.items():
        actual, other = rows[uid, 0], rows[uid, 1]
        audit = last[uid,]
        _require(all(actual[k] == other[k] for k in ("energy", "fee", "tick", "choice", "rival")),
                 "unmatched fork conditions")
        _require(actual["choice"] == c["choice"] == audit["choice"] and
                 actual["tick"] == c["tick"] and actual["action"] == c["action"] == audit["actual"]
                 and actual["final_energy"] == c["energy_after"], "observed divergence")
        _require([r["uid"] for r in audit["rivals"]] == c["rivals"] and
                 other["rival"] == c["rivals"][0] and other["action"] != c["action"] and
                 all(r["action"] == other["action"] for r in audit["rivals"]), "rival mismatch")
        for r in (actual, other):
            movement = r["energy"]-r["fee"]-(r["action"] != 0)+r["harvest"]-r["ready"]
            _require((movement > 0 if 1 <= r["action"] <= 4 else movement == 0) and
                     r["alive"] and r["ready"] == r["final_energy"], "one-tick accounting")
        ledger.append(dict(uid=uid, choice=c["choice"], tick=c["tick"], rival=other["rival"],
                           actual=actual["action"], alternative=other["action"],
                           energy_delta=actual["ready"]-other["ready"],
                           health_delta=actual["health"]-other["health"],
                           birth_delta=actual["world_births"]-other["world_births"]))
    delta = [r["energy_delta"] for r in ledger]
    return dict(cases=ledger, gains=sum(x > 0 for x in delta), losses=sum(x < 0 for x in delta),
                ties=delta.count(0), positive_units=sum(x for x in delta if x > 0),
                negative_units=sum(x for x in delta if x < 0), net=sum(delta))


def build():
    """Follow the frozen cohort to its last observation and reconstruct the paired costs."""
    transmission = _read(_TX+"results.json", _ANCHORS)
    contrasts = _read(_CHOICES+"summary.json", _ANCHORS)
    pins = dict(_ANCHORS)
    for prefix, manifest in ((_TX, transmission), (_CHOICES, contrasts)):
        pins.update({prefix+name: value for name, value in manifest["hashes"].items()})
    seed = contrasts["seed"]
    _require(contrasts["transmission"] == pins[f"{_TX}{seed}.json"], "inconsistent source history")
    cohort, worlds, endpoint, capture = _transmission(pins, seed)
    _require(cohort["frozen_births"] == transmission["births"], "total frozen births")
    cases = _choices(pins, endpoint, *capture)
    payoff = _payoff(pins, cases)
    return dict(
        schema="eimf.inheritance.v1", revision=BASELINE, track="cpu", phase="development",
        source_sha256=pins, cohort=cohort, worlds=worlds, endpoint=endpoint, payoff=payoff,
        limitations={
            "transmission": "Specific copies persisted through births under a mutation freeze. "
                            "The comparison covers only variable controller strands.",
            "establishment": "New motor responses also appeared in extinct worlds. "
                             "An introduced lineage and a matched competitor were never compared.",
            "inheritance": "New pairings can change a choice history. Adaptive benefit across "
                           "independent origins and inheritance of learning remain unresolved.",
            "regression": "A lost copy or a one-tick energy loss is insufficient. "
                          "Compare archived ancestors and descendants on a common capability assay.",
        },
    )


def markdown(result):
    c, e, p = result["cohort"], result["endpoint"], result["payoff"]
    times = [r["choice"] for r in p["cases"]]
    return "\n".join([
        "## Controller transmission and immediate cost",
        "",
        f"Of {c['selected']} CPU histories selected for recovery coverage, {c['entrants']} reached "
        f"tick 57,600 and {c['survived']} reached tick 72,000. Across {c['frozen_births']:,} "
        f"births during the mutation freeze, {c['lost_with_new_response']} subsequently extinct "
        "worlds also produced a motor response absent at entry.",
        "",
        f"In world {e['seed']}, {e['retained_copies']} of {e['entry_copies']:,} entry copies "
        f"reached the endpoint in {e['unique_pairs']} sequence pairs. {e['recombined']} of "
        f"{e['members']} individuals carried a pairing absent at entry.",
        "",
        f"Across {e['choices']:,} recorded choices, no single entry controller could match the "
        f"full history for {e['unmatched']} individuals. At choice 16 this count was "
        f"{e['unmatched_at_16']} of {e['exposed_at_16']} exposed individuals. First separations "
        f"ranged from choice {min(times)} to {max(times)}.",
        "",
        f"Against the last matching alternatives there were {p['gains']} immediate gains "
        f"(+{p['positive_units']}) and {p['losses']} losses ({p['negative_units']}). "
        f"Net energy difference {p['net']}. Each fork covers one tick in a selected survivor.",
        "",
        *(f"- **{scope.capitalize()}** — {text}" for scope, text in result["limitations"].items()),
        "",
    ])
