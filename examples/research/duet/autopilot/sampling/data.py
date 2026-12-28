"""Read-only comparison inputs from the published recovery journal and summaries."""
import csv
import hashlib
import json
from pathlib import Path

if __package__:
    from .policy import TIMES
else:
    from policy import TIMES

HERE = Path(__file__).resolve().parent
LOCKS = {
    "sampling/PLAN.md": "51d1767a7366dcb4fa7a2b231d33e5fd399c8abb597276e40b829db3e07d3f92",
    "sampling/policy.py": "5d2f8575a906137bfef05972d4d9423b7f3a2fb3f316ea1f8e612655c968c59d",
    "release/A/rules.json": "5a2e0b3735e7239a5559a9f07e945e5b15af4a6d0f494edbd052816670b41585",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def journal(folder):
    """Check links and stored results. Do not repair or create a missing journal."""
    head_doc = json.loads((folder / "journal.json").read_bytes())
    head = head_doc["head"]
    check(sha(encode(head)) == head_doc["sha256"], "Damaged head")
    tip = sha(encode(head["spec"]))
    batches = {}
    files = sorted(folder.glob("[0-9]*.json"))
    check(len(files) == head["count"], "Unsettled journal")
    for number, path in enumerate(files, 1):
        raw = path.read_bytes()
        doc = json.loads(raw)
        event = doc["event"]
        check(event["number"] == number and event["previous"] == tip
              and doc["sha256"] == sha(encode(event)), "Damaged journal chain")
        tip = sha(raw)
        if event["kind"] == "done":
            check(event["key"] not in batches, "Repeated result")
            batches[event["key"]] = event["data"]
    check(tip == head["tip"], "Wrong journal tip")
    return head["spec"]["design"], batches, tip


def table(path):
    if not path.exists():
        return []
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def load(letter, root=HERE.parent):
    for name, digest in LOCKS.items():
        check(sha((root / name).read_bytes()) == digest, f"Changed lock {name}")
    fit = json.loads((root / "release/A/rules.json").read_bytes())
    rule, = [r for r in fit["models"] if r["feature"] == fit["selected"]]
    sample, release = root / "samples" / letter, root / "release" / letter
    report = json.loads((release / "report.json").read_bytes())
    design, batches, tip = journal(release / "journal")
    check(sha((sample / "origins.csv").read_bytes()) == design["survey"], "Survey drift")
    origins = table(sample / "origins.csv")
    entrants = [r for r in origins if int(r["living"])]
    eligible = [int(r["seed"]) for r in entrants if int(r["end"]) and not int(r["restricted"])]
    eligible.sort(key=lambda s: sha(f"time-loss:{s}".encode()))
    chosen = eligible[:design["limit"]]
    check(eligible == report["eligible"] and chosen == report["selected"] == design["selected"],
          "Source denominators differ")
    check(bool(report["training"]) == (letter == "A") and report["selected_rule"] == rule["feature"],
          "Wrong model or cohort role")
    if letter != "A":
        frozen = sha(json.dumps(fit, sort_keys=True, separators=(",", ":")).encode())
        check(design["frozen"] == frozen and not set(fit["origins"]) & {int(x["seed"]) for x in origins},
              "Model drift or overlap with A")
        check(batches["predictions"] == json.loads((release / "predictions.json").read_bytes()),
              "Missing or changed forecast")
        if "pulses" in batches:
            check(list(batches).index("predictions") < list(batches).index("pulses"), "Late prediction batch")
    else:
        check(sorted(chosen) == fit["origins"], "Different calibration origins")

    controls, pulses = batches.get("controls", {}), batches.get("pulses", {})
    contexts = {}
    for r in table(release / "controls.csv"):
        seed, field = int(r["origin"]), int(r["field"])
        key = (seed, field)
        check(key not in contexts, "Repeated controls")
        left, right = [controls[f"{seed}_{field}_{t}"] for t in (0, 14400)]
        match = bool(left["end"] and not right["end"])
        check((int(r["intact"]), int(r["sustained"]), r["eligible"]) ==
              (left["end"], right["end"], str(match)), "Invalid control summary")
        margins = {}
        if match:
            for t, frame in zip(TIMES, right["frames"], strict=True):
                value = -t if rule["feature"] == "duration" else frame[rule["feature"]]
                margins[t] = 2 * value - rule["twice_cutoff"]
                if letter != "A":
                    prior = batches["predictions"][f"{seed}_{field}"][str(t)]
                    check(prior[rule["feature"]] == int(margins[t] >= 0), "Prediction disagreement")
        contexts[key] = dict(origin=seed, field=field, intact=left["end"], sustained=right["end"],
                             control_ticks=left["ticks"] + right["ticks"], margins=margins, answers={})
    expected = {(o, f) for o in chosen for f in [o, *design["fields"]]}
    check(set(contexts) == expected and len(controls) == 2 * len(contexts), "Missing control context")

    for r in table(release / "responses.csv"):
        seed, field, t = int(r["origin"]), int(r["field"]), int(r["duration"])
        ctx = contexts[seed, field]
        check(t in ctx["margins"] and t not in ctx["answers"], "Missing control or duplicate duration")
        result = pulses[f"{seed}_{field}_{t}"]
        ref = controls[f"{seed}_{field}_14400"]["frames"]
        index = TIMES.index(t)
        check(result["frames"][:index+1] == ref[:index+1]
              and all(int(r[k]) == v for k,v in ref[index].items()), "Restoration census drift")
        check(all(int(r[k]) == result[k] for k in ("ticks", "end", "decisions", "altered")),
              "Pulse summary drift")
        ctx["answers"][t] = (result["end"], result["ticks"])
    check(all(set(c["answers"]) == set(c["margins"]) for c in contexts.values()), "Missing pulse")
    n = sum(len(c["answers"]) for c in contexts.values())
    cost = sum(x["ticks"] for block in (controls, pulses) for x in block.values())
    check(n == len(pulses) and n + len(controls) == report["executions"]
          and cost == report["challenge_world_ticks"], "Wrong reference accounting")
    meta = dict(cohort=letter, calibration=letter == "A", starts=len(origins), entrants=len(entrants),
                eligible_origins=len(eligible), selected_origins=len(chosen), selected=chosen,
                journal_tip=tip, survey_sha256=design["survey"], feature=rule["feature"],
                twice_cutoff=rule["twice_cutoff"], locks=LOCKS, reference_ticks=cost,
                distinct_reference_requests=report["executions"])
    return meta, list(contexts.values())
