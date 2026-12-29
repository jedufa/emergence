"""Read the pinned W32 archive. Never run or import the simulator or the investigators."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path

from . import BASELINE


_SOURCE = Path(__file__).resolve().parents[1] / "autopilot" / "lifetime"
_SHA256 = {
    "access/data/level.jsonl": "8d6b16e8d48c308e0ac3dee82e6d64c614c2763b0e0b5810b135f41bf1e3b499",
    "access/data/order.jsonl": "96c6fc8be7682ca0d0354b5422846caab0900d0c90f40a7c2f2ec9851577b084",
    "durable/results.json": "c81a53488c982db1a92be9a3249768219df55fd1dedd2621c79a25d9b5fe435d",
    "living/data/branches.csv": "cfe27debf1ed89087d18466f44890d7a5e24c2ba4efdf5fa9f02984e6f21a216",
    "living/data/origins.csv": "216c686f8f0caecc936ead90c4b53a9511233c9bb0de66ee2309eba283458f26",
    "needs/data/effects.csv": "1c6384084bcc4949b85b416338a78088217d9b97db7f69e4258beff242cca082",
    "reference/data/branches.csv": "2441c11186435c9876eee88f93892f5e001d5e56d8bbd9e997af561192c0c7f1",
    "reversal/data/bounds.json": "783a11577f165cf1d740bef78520ca759d50c986e5994f854035d3c4a88719f3",
    "reversal/data/level.jsonl": "0521eccb77e9ad858a69abf1d31753b4ecbea421e001f7e21e416602445c0021",
    "reversal/data/order.jsonl": "618ff3a955b7f182f7e1b958392f61da1fb99f41ef1a324b790261ab8778f8b0",
    "reversal/data/repeat-level.jsonl": "e5826891595566009dd649be755bc77acff0d9fb8f046d876fbb2e69efd8f4e1",
    "reversal/data/repeat-order.jsonl": "a8a017243f94984f8a09d6d7c8f20ca8ddb6623b61fbea6e35b9d68237252a0e",
    "rosters/data/countercheck.json": "c15ab30ae8e2bd1340b1455ca1ddb3a41bdea1b6e33e79653e7b9af33595f15b",
    "rosters/data/level-1.jsonl": "e3c812f9b235e5f9594cb90474083b286115bd53ca15e54b1f5af7b1522a5ad3",
    "rosters/data/level-2.jsonl": "a5e27de89a36ca5e3306fa419ae9666e2ba4a6537475b93e3abf2df3ceebd1fb",
    "rosters/data/level-3.jsonl": "d7f925a55708de08f5094a58742a0914ca60f2cb5cde2ed6cdfd40416d0c00a6",
    "rosters/data/level-4.jsonl": "8087468d879ed7d15da6aa21d9793df2a0320b623fed8ae5d5371c82dd73c925",
    "rosters/data/level-5.jsonl": "3aa40d9519bdf9b8014ccf7d3a6eb1f9e7a3de9eb20bc3b1e648d66e6d2810a8",
    "rosters/data/order-1.jsonl": "6f210b6f7599fb4055d3818402fe052eb7662f110051926be5e7a188bb045192",
    "rosters/data/order-2.jsonl": "a8956be02828b2b7853da1b5190de59558b6711fa2b984b62ef18d52d499430a",
    "rosters/data/order-3.jsonl": "def126b1889bf04ccf878eb5d49e67a530f47bd4aaccbd07ae50e97f7104d700",
    "rosters/data/order-4.jsonl": "fe17a37f940de143426ab049eb530f804ea44711aa903c6711fff15979c9fdf3",
}
_FAMILIES = ("level", "order")
_STOCKS = ("8", "16", "32", "64", "abundant")
_ARMS = ("switch", "steady", "scrambled", "neutral", "reset", "sham")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"W32 historical evidence: {reason}")


def _read(name, pins=_SHA256):
    """Use only the bytes checked here, even if a checkout moves during reduction."""
    source = _SOURCE / name
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise ValueError(f"unavailable historical evidence: {name}") from exc
    _require(sha256(data).hexdigest() == pins[name], f"unexpected digest for {name}")
    if name.endswith(".txt"):
        return data.decode("ascii").splitlines()
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in data.splitlines()]
    if name.endswith(".csv"):
        # Keep category labels (including stock) distinct from physical counts.
        return [{k: int(v) if k != "stock" and v.lstrip("-").isdigit() else v
                 for k, v in row.items()}
                for row in csv.DictReader(StringIO(data.decode("utf-8")))]
    return json.loads(data)


def _index(rows, fields, expected):
    by_key = {tuple(r[k] for k in fields): r for r in rows}
    _require(len(by_key) == len(rows) and by_key.keys() == set(expected),
             f"duplicate, missing or unexpected {fields}")
    return by_key


def _cohort():
    origins = {}
    subjects = {}
    for family in _FAMILIES:
        rows = _read(f"reversal/data/{family}.jsonl")
        _require(len(rows) == 256, "family assignments")
        for r in rows:
            seed = r["seed"]
            _require(seed not in origins, "duplicate assignment")
            origins[seed] = family
            if r["sample_active"]:
                roster = r["roster"]
                uid = min(roster, key=lambda a: (a[3], a[0]))[0]
                _require(uid == int(r["capture"]["agent"]), "ranked subject")
                subjects[seed] = r
            else:
                _require(not r["roster"] and not r["capture"], "lost origin has a subject")
    living = _index(_read("living/data/origins.csv"), ["seed"], product(origins))
    sampled = {}
    for (seed,), r in living.items():
        _require(origins[seed] == r["family"], "origin family drift")
        if seed in subjects:
            _require(r["status"] in ("entry_loss", "exposed") and
                     r["uid"] == int(subjects[seed]["capture"]["agent"]), "changed sample")
            sampled[seed] = r
        else:
            _require(r["status"] == "lost" and r["uid"] == "", "lost origin replaced")
    losses = sorted(s for s, r in sampled.items() if r["status"] == "entry_loss")
    counts = dict(assigned=len(origins), early_losses=len(origins)-len(subjects),
                  sampled=len(subjects), entry_losses=len(losses), entry_loss_seeds=losses,
                  entrants=len(subjects)-len(losses), sample_tick=57596, entry_tick=57600)
    return origins, subjects, sampled, counts


def _detached(subjects, sampled):
    # Recount the two histories from paired per-agent records in original slot order.
    names = [name for name in _SHA256 if name.startswith("rosters/data/") and name.endswith(".jsonl")]
    blobs = [r for name in names for r in _read(name)]
    census = _index(blobs, ["seed"], product(subjects))
    families = {family: Counter() for family in _FAMILIES}
    stages = Counter()
    candidates = set()
    for (seed,), blob in census.items():
        source, result = subjects[seed], blob["result"]
        counts = families[sampled[seed]["family"]]
        _require(blob["proof"]["frame_sha256"] == source["frame_sha256"], "roster frame")
        switches = 0
        for member, stage, vector in zip(source["roster"], result["codes"],
                                         result["measures"], strict=True):
            hidden, scores, wins, gap1, gap2, post, other, last, other_last = vector
            stages[stage] += 1
            switches += wins > 0
            if post >= 12 and last >= 6:
                candidates.add((seed, member[0]))
            counts.update(eligible=1, hidden=hidden > 0, scores=scores > 0, switches=wins > 0,
                          any_joint=gap1+gap2 > 0, gap_pass=max(gap1, gap2) >= 3,
                          screen=min(gap1, gap2) >= 3 and min(post, other) >= 12
                          and min(last, other_last) >= 6)
        counts.update(switch_origins=switches > 0, sampled=1)
    out = Counter()
    for counts in families.values():
        out.update(counts)

    cases = _read("rosters/data/countercheck.json")["cases"]
    _index(cases, ["seed", "uid"], candidates)
    countercheck = dict(selected=len(cases), origins=len({r["seed"] for r in cases}),
                        steady_identical=sum(r["steady_identical"] for r in cases),
                        noise_accuracy=sum(r["noise_accuracy"] for r in cases), cases=cases)
    proof = _read("reversal/data/bounds.json")
    reasons = Counter()
    for family in _FAMILIES:
        row = proof["families"][family]
        _require(row["census_sha256"] == _SHA256[f"reversal/data/{family}.jsonl"] and
                 row["tested"] == sum(s["family"] == family for s in sampled.values()),
                 "bound population drift")
        reasons.update({k: row[k] for k in ("structural", "cue", "scalar", "unresolved")})
    _require(sum(reasons.values()) == len(subjects), "bounds denominator")
    bounds = dict(reasons, excluded=len(subjects)-reasons["unresolved"], scope=proof["scope"])
    return dict(out, roster_stages=dict(stages), countercheck=countercheck, bounds=bounds,
                by_family={k: dict(v) for k, v in families.items()})


def _exposure(rows, sampled):
    complete = [r for r in rows if r["ticks"] == sampled[r["seed"]]["horizon"]]
    both = [r for r in complete if all(r[f"rest{i}"] and r[f"gather{i}"] for i in (1, 2))]
    signs = Counter(r["seed"] for r in both
                    if all(r[f"positive{i}"] and r[f"negative{i}"] for i in (1, 2)))
    return dict(copies=len(rows), entry_losses=sum(not r["ticks"] for r in rows),
                complete=len(complete), alive_at_end=sum(not r["deaths"] for r in complete),
                complete_without_harvest=sum(not r["gather"] for r in complete),
                complete_both=len(both), complete_both_signs=sum(signs.values()),
                both_polarities=sum(n == 2 for n in signs.values()),
                net=sum(r["net"] for r in rows), scheduled_per_window=len(rows)*16,
                correct=[sum(r[f"correct{i}"] for r in rows) for i in (1, 2)])


def _living(sampled):
    rows = _read("living/data/branches.csv")
    arms = _index(rows, ["stock", "arm", "seed", "polarity"],
                  product(_STOCKS, _ARMS, sampled, (-1, 1)))
    for (stock, arm, seed, polarity), r in arms.items():
        s = sampled[seed]
        _require(r["uid"] == s["uid"] and (r["ticks"] == 0) == (s["status"] == "entry_loss"),
                 "branch subject or exposure mismatch")
        _require(r["net"] == r["earned"]-r["lost"]-r["upkeep"]-r["activity"]-r["movement"],
                 "energy accounting")
        if arm == "sham":
            _require(dict(r, arm="switch") == arms[stock, "switch", seed, polarity], "sham drift")

    stocks, controls = {}, {}
    for stock in _STOCKS:
        groups = {}
        for arm in _ARMS:
            copies = [arms[stock, arm, seed, p] for seed, p in product(sampled, (-1, 1))]
            groups[arm] = _exposure(copies, sampled)
        stocks[stock] = groups.pop("switch")
        controls[stock] = groups
        paired = Counter(dict.fromkeys(("both", "stock_only", "abundant_only", "neither"), 0))
        for seed, polarity in product(sampled, (-1, 1)):
            horizon = sampled[seed]["horizon"]
            condition = arms[stock, "switch", seed, polarity]["ticks"] == horizon
            reference = arms["abundant", "switch", seed, polarity]["ticks"] == horizon
            label = ("both" if condition else "abundant_only") if reference else (
                "stock_only" if condition else "neither")
            paired[label] += 1
        stocks[stock]["paired_completion"] = dict(paired)
    return dict(branches=len(rows), stocks=stocks, controls=controls)


def _history(sampled):
    rows = _read("needs/data/effects.csv")
    exposed = {s for s, r in sampled.items() if r["status"] == "exposed"}
    profiles = [("silence", "native", 0), *product(("wide", "local"), ("native", "disabled"),
                                                    range(1, 12))]
    keys = ((s, *p) for s, p in product(exposed, profiles))
    _index(rows, ["seed", "kind", "loop", "lag"], keys)
    _require(all(sampled[r["seed"]]["uid"] == r["uid"] for r in rows), "history UID drift")
    result = {}
    for kind, loop in sorted({(kind, loop) for kind, loop, _ in profiles}):
        matched = [r for r in rows if r["kind"] == kind and r["loop"] == loop]
        label = kind if loop == "native" else kind+"_disabled"
        result[label] = dict(
            entrants=len(exposed), changed=len({r["seed"] for r in matched if r["changed"]}),
            task_changed=len({r["seed"] for r in matched if r["task_changed"]}),
            pairs=sum(r["pairs"] for r in matched), flips=sum(r["flips"] for r in matched),
        )
    return result


def _access(origins, sampled):
    encodings = ("raw", "cue", "feedback", "both", "all")
    tallies = {k: Counter() for k in encodings}
    families = {}
    for family in _FAMILIES:
        summary = {k: Counter() for k in encodings}
        rows = _read(f"access/data/{family}.jsonl")
        _index(rows, ["seed"], ((s,) for s, f in origins.items() if f == family))
        for r in rows:
            seed = r["seed"]
            if seed not in sampled:
                _require(r["status"] == "lost", "access loss drift")
                continue
            _require(r["status"] == "tested" and sampled[seed]["uid"] == r["uid"],
                     "access UID mismatch")
            for name in encodings:
                arm = r["arms"][name]
                intact = arm["intact"][14] > 0
                edited = arm["counts"]["switch"]
                summary[name].update(tested=1, attempts=r["attempts"], changed=r["changed"],
                                     expressed=r["expressed"], intact_switch=intact,
                                     gained_switch=not intact and edited > 0,
                                     switching_edits=edited, screen=arm["counts"]["screen"])
        families[family] = {k: dict(v) for k, v in summary.items()}
        for name in encodings:
            tallies[name].update(summary[name])
    return dict(by_family=families, **{k: dict(v) for k, v in tallies.items()})


def _calibration():
    families = {}
    for family in _FAMILIES:
        rows = _read(f"reversal/data/repeat-{family}.jsonl")
        _index(rows, ["family", "start"], product((family,), range(38100001, 38100801, 8)))
        learners = {"one-shot", "inference"}
        names = sorted(rows[0]["results"])
        _require(len(names) == 12 and learners.issubset(names), "calibration strategies")
        counts = {}
        for name in names:
            cases = [r["results"][name] for r in rows]
            # Frozen repeat v1.2 used integer margins summed across eight paired schedules.
            passes = [c["screen_count"] >= 6 and
                      all(min(c["margins"][m]) >= 26 for m in ("noise", "shortcut", "scrambled"))
                      for c in cases]
            _require(passes == [c["passed"] for c in cases], "panel result drift")
            counts[name] = dict(positive=name in learners, panels=len(cases), flags=sum(passes),
                                first_pair=sum(c["first"] for c in cases))
        families[family] = counts
    return families


def _controls():
    reference = _read("reference/data/branches.csv")
    recovery = _read("durable/results.json")
    joins = sum(len(row["joins"]) for row in recovery["rows"])
    # These are separate panels. Counts must not be added to the 512 assignments.
    return dict(
        supplied_rule=dict(origins=len({r["seed"] for r in reference}), branches=len(reference),
                           decisions=sum(r["ticks"] for r in reference),
                           energy_by_arm_at_stock8={
                               arm: sum(r["net"] for r in reference
                                        if r["stock"] == "8" and r["arm"] == arm)
                               for arm in sorted({r["arm"] for r in reference})}),
        recovery=dict(selected_histories=len(recovery["rows"]), joins_per_build=joins,
                      builds=sorted(recovery["sources"]), reported_restarts=joins*len(recovery["sources"])),
    )


def build():
    """Reconstruct development evidence only. No eligibility for new confirmation."""
    origins, subjects, sampled, cohort = _cohort()
    return dict(
        schema="eimf.history.v1", revision=BASELINE, track="cpu", phase="development",
        source_sha256=dict(_SHA256), cohort=cohort, detached=_detached(subjects, sampled),
        living=_living(sampled), access=_access(origins, sampled), history=_history(sampled),
        calibration=_calibration(), controls=_controls(),
        limitations=[
            "Fixed historical assignments overlap across assays. Members, edits, stocks and copies share origins.",
            "Recount from archived records. No new development, native replay, live threshold assay or GPU evidence.",
            "The detached bounds apply to the ranked programs on their assigned schedules only.",
            "History perturbations need not be physically reachable. Counterchecks are exploratory.",
            "Calibration uses synthetic strategies. The supplied living rule changes the controller.",
            "A different choice alone cannot establish learning, benefit or inheritance.",
        ],
    )


def markdown(result):
    """Render a compact account with the denominator named for every comparison."""
    c, d = result["cohort"], result["detached"]
    checks, bounds = d["countercheck"], d["bounds"]
    rows = [
        "## Historical W32 evidence",
        "",
        f"CPU development archive at `{result['revision']}`. "
        f"{c['assigned']} assigned origins, {c['early_losses']} lost before tick "
        f"{c['sample_tick']}, {c['sampled']} sampled. "
        f"{c['entry_losses']} sampled individuals died before tick {c['entry_tick']}, "
        f"leaving {c['entrants']} living entrants.",
        "",
        "### Detached histories",
        "",
        f"Of {d['eligible']:,} eligible individuals, {d['hidden']:,} showed distinct private states, "
        f"{d['scores']:,} changed scores and {d['switches']:,} changed actions across "
        f"{d['switch_origins']} origins. {d['gap_pass']} reached three paired hits at either gap. "
        f"Archived bounds excluded {bounds['excluded']} ranked snapshots on this task.",
        "",
        f"{checks['selected']} individuals from {checks['origins']} origins met the accuracy "
        f"cutoffs on the informative history alone. {checks['steady_identical']} repeated every "
        f"choice under a stable mapping. {checks['noise_accuracy']} met the cutoffs with noise.",
        "",
        "### Living exposure",
        "",
        "Switched copies include both polarities and all entry losses. Completion includes a "
        "possible fatal final choice. The last two columns require both task actions and both "
        "signs of surviving feedback in each post-change window.",
        "",
        "| Stock | Scheduled copies | Complete | Complete without gathering | Net energy, all copies | Complete with both signs | Subjects qualifying in both polarities |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stock in _STOCKS:
        r = result["living"]["stocks"][stock]
        rows.append(f"| {stock} | {r['copies']} | {r['complete']} | {r['complete_without_harvest']} "
                    f"| {r['net']:,} | {r['complete_both_signs']} | {r['both_polarities']} |")
    h, a = result["history"], result["access"]["raw"]
    rows.extend([
        "", "### Computational diagnostics", "",
        f"A wide perturbation of one private reading changed actions in {h['wide']['changed']} "
        f"of {c['entrants']} entrants. Local changes did so in {h['local']['changed']}. "
        f"Across {a['attempts']:,} single edits with original encoding and zero initial memory, "
        f"{a['gained_switch']} of {a['tested']} sampled controllers gained a post-gap action "
        f"change. {a['screen']} edited cases passed the full detached screen.",
        "", "### Separate controls", "",
    ])
    for family in _FAMILIES:
        controls = result["calibration"][family]
        hits = [controls[name]["flags"] for name in ("inference", "one-shot")]
        false = [v["flags"] for v in controls.values() if not v["positive"]]
        rows.append(f"- {family.capitalize()} used {controls['one-shot']['panels']} shared panels "
                    f"per strategy. Inference and one-shot flags were {hits[0]} and {hits[1]}. "
                    f"Maximum among {len(false)} shortcut strategies was {max(false)}.")
    supplied = result["controls"]["supplied_rule"]
    restarts = result["controls"]["recovery"]["reported_restarts"]
    rows.extend([
        f"- Supplied policy study covered {supplied['decisions']:,} live choices across "
        f"{supplied['origins']} origins. The separate recovery archive reports "
        f"{restarts} restarts across builds.", "", "### Scope", "",
        *(f"- {text}" for text in result["limitations"]),
    ])
    return "\n".join(rows) + "\n"
