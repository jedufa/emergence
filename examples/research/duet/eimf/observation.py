"""Read-only W32 recurrence observations. See OBSERVATION.md for the input contract."""

import csv
import io
import json
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path

from .records import digest


PROTOCOL = "eimf.cpu.w32.bounded64.v1"
ARCHIVE_STUDY = "duet-unselected-longitudinal"
ARCHIVE = Path(__file__).resolve().parents[1] / "autopilot/lifetime"
ASSIGNMENTS = "unselected/assignments.csv"
PINS = {
    ASSIGNMENTS: "f9e9a6ac25a5e88fdd166ffd7c5f4eaa57a4737cd811df5c2cd4d3e9af59d1cf",
    "unselected/data/main.jsonl": "fdac19564664cc3741611d1c587b31498bcde924ed4cbc63b3deb03f54b27c7b",
    "longitudinal/data/main.jsonl": "ecd38ca55b00234c865dc9ebacf3ebfd6ebf178d09fedb1493cb6c1013ebc7ff",
}
# Published digest of the scalar oracle records, including controls and all gaps.
REPLAYS = {
    2382: "bbf580c6ea80d245567a37752d51182be7f075de64fff830bb1fc07521a5cc1e",
    57596: "ebf0edab5f80b2f3236148b12b05c82d8d439d02eaeb2ab97fbfe32a2ef871ce",
}
STRUCTURE = ("nonempty", "active_loop", "loop_and_sense", "input_to_loop", "motor_path")
EFFECTS = ("hidden", "score", "action")
SIGNALS = STRUCTURE + ("distinct_oldest", "exposed") + EFFECTS
STATUSES = ("sampled", "extinct", "no_eligible", "missing")


def _read(name):
    content = (ARCHIVE / name).read_bytes()
    if sha256(content).hexdigest() != PINS[name]:
        raise ValueError(f"unrecognized observation source {name}")
    return content


def _paths(strands, offsets):
    """Necessary graph paths. Opposing signed paths can still cancel."""
    def weight(index):
        return sum(s[index] for s in strands if index < len(s))

    from_input, through_loop = [], []
    loop = sensor = motor_path = False
    for i, start in enumerate(offsets):
        parents = [j for j in range(i) if weight(start + 9 + 2*j)]
        diagonal = bool(weight(start + 9 + 2*i))
        observes = bool(weight(start))
        loop |= diagonal
        sensor |= observes
        from_input.append(observes or any(from_input[j] for j in parents))
        through_loop.append((diagonal and from_input[i]) or any(through_loop[j] for j in parents))
        # A common offset to all seven scores cannot change the argmax.
        if through_loop[i] and len({weight(start + 2 + k) for k in range(7)}) > 1:
            motor_path = True
    return dict(nonempty=bool(offsets), active_loop=loop, loop_and_sense=loop and sensor,
                input_to_loop=any(through_loop), motor_path=motor_path)


def _archive_wave(name, tick, assignments, lost):
    # Keep the scalar archive reader local. profile() requires no project imports.
    from ..autopilot.lifetime import persistence as p

    rows = _read(name + "/data/main.jsonl").splitlines()
    replay = sha256()
    for origin, line in zip(assignments, rows, strict=True):
        item = json.loads(line)
        if origin != item["seed"] or bool(item["sample_active"]) != (item["ticks"] > tick):
            raise ValueError(f"archive assignment or tick mismatch at {origin}")
        probe = dict(origin=origin, tick=tick)
        identity = tuple(item[k] for k in ("ticks", "decisions", "births", "end_active",
                                           "frame_sha256", "prior_sha256"))
        if origin in lost and identity != lost[origin]:
            raise ValueError(f"changed terminal history at {origin}")
        if not item["sample_active"]:
            lost[origin] = identity
            yield dict(probe, status="extinct")
            continue
        if item["capture"] is None:
            yield dict(probe, status="no_eligible")
            continue
        cap = dict(item["capture"], seed=str(origin))
        strands, width, _, readings, _, _ = p.decode(cap)
        facts = _paths(strands, p.OFFSETS[:width])
        facts["distinct_oldest"] = readings[0] != readings[1]
        facts["exposed"] = bool(width) and facts["distinct_oldest"]
        effect = (False, False, False) if not width else None
        if width:
            for sequence in range(len(p.SEQUENCES)):
                for values, flags in p.oracle(cap, sequence):
                    replay.update((",".join(map(str, values)) + "\n").encode("ascii"))
                    if p.SEQUENCES[sequence] == "bounded" and values[2:4] == [0, 64]:
                        effect = flags
        if effect is None:
            raise ValueError("missing bounded private observation")
        facts.update(zip(EFFECTS, effect, strict=True))
        yield dict(probe, status="sampled", uid=int(cap["agent"]), **facts)
    if replay.hexdigest() != REPLAYS[tick]:
        raise ValueError(f"scalar replay changed at tick {tick}")


def _ids(values, field):
    ids = list(values)
    bits = {"origin": 32, "tick": 64}[field]
    if (not ids or any(type(v) is not int or not 0 <= v < 2**bits for v in ids)
            or len(ids) != len(set(ids))):
        raise ValueError(f"expected unique unsigned {bits}-bit {field} IDs")
    return sorted(ids)


def _validate(row):
    common = {"origin", "tick", "status"}
    if not isinstance(row, dict) or not common <= row.keys() or row["status"] not in STATUSES:
        raise ValueError("invalid observation fields or status")
    if any(type(row[k]) is not int for k in ("origin", "tick")):
        raise ValueError("expected integer origin and absolute tick")
    if not (0 <= row["origin"] < 2**32 and 0 <= row["tick"] < 2**64):
        raise ValueError("observation outside native origin or tick range")
    if row["status"] != "sampled":
        if row.keys() != common:
            raise ValueError("a missing observation cannot contain signal values")
        return
    if (row.keys() != common | {"uid", *SIGNALS} or type(row["uid"]) is not int
            or not 0 < row["uid"] < 2**64 or any(type(row[k]) is not bool for k in SIGNALS)):
        raise ValueError("invalid sample identity or signal")
    if row["exposed"] != (row["nonempty"] and row["distinct_oldest"]):
        raise ValueError("inconsistent diagnostic opportunity")
    requires = list(zip(STRUCTURE[1:], STRUCTURE)) + [
        ("hidden", "exposed"), ("hidden", "input_to_loop"), ("score", "hidden"),
        ("action", "score"), ("action", "motor_path"),
    ]
    for signal, prerequisite in requires:
        if row[signal] and not row[prerequisite]:
            raise ValueError(f"{signal} requires {prerequisite}")


class _Continuity:
    """W32 issues increasing UIDs. Ages 7 through 128 span at most 121 ticks."""

    def __init__(self):
        self.terminal = set()
        self.retired = defaultdict(int)
        self.recent = defaultdict(dict)
        self.expiry = deque()

    def observe(self, row):
        origin, tick, status = row["origin"], row["tick"], row["status"]
        while self.expiry and self.expiry[0][0] < tick:
            _, old_origin, old_uid = self.expiry.popleft()
            self.retired[old_origin] = max(old_uid, self.retired[old_origin])
            self.recent[old_origin].pop(old_uid, None)
        if origin in self.terminal and status != "extinct":
            raise ValueError("changed terminal status")
        if status == "extinct":
            self.terminal.add(origin)
        if status == "no_eligible":
            # Previously eligible individuals and all older UIDs cannot become young again.
            self.retired[origin] = max(self.retired[origin], max(self.recent[origin], default=0))
        if status != "sampled":
            return
        uid = row["uid"]
        if uid <= self.retired[origin]:
            raise ValueError("UID reused beyond its eligible age or after loss of eligibility")
        structure = tuple(row[k] for k in STRUCTURE)
        if uid not in self.recent[origin]:
            self.recent[origin][uid] = structure
            self.expiry.append((tick + 121, origin, uid))
        elif self.recent[origin][uid] != structure:
            raise ValueError("inherited structure changed within one UID")


def _changes(before, after):
    pairs = [(old, after[key]) for key, old in before.items()
             if old["status"] == after[key]["status"] == "sampled"]
    result = {
        "paired_samples": len(pairs),
        "changed_uid": sum(a["uid"] != b["uid"] for a, b in pairs),
        "newly_extinct": sum(before[key]["status"] in ("sampled", "no_eligible")
                             and b["status"] == "extinct" for key, b in after.items()),
        "unresolved_pairs": sum("missing" in (before[key]["status"], b["status"])
                                for key, b in after.items()),
        "signals": {},
    }
    for signal in SIGNALS:
        eligible = [(a, b) for a, b in pairs if signal not in EFFECTS
                    or (a["exposed"] and b["exposed"])]
        result["signals"][signal] = {
            "comparable": len(eligible),
            "appeared": [a["origin"] for a, b in eligible if not a[signal] and b[signal]],
            "disappeared": [a["origin"] for a, b in eligible if a[signal] and not b[signal]],
            "present_at_both": sum(a[signal] and b[signal] for a, b in eligible),
        }
    return result


def _opportunities(panel):
    """Track intersections explicitly. Hardware paths and varied histories can be disjoint."""
    funnel = ("nonempty", "exposed", "input_to_loop", "motor_path", *EFFECTS)
    remaining = [row for row in panel.values() if row["status"] == "sampled"]
    counts = {}
    for signal in funnel:
        remaining = [row for row in remaining if row[signal]]
        counts[signal] = len(remaining)
    return counts


FOLLOW_UP = {
    "hidden_only": "Inspect sign changes, silent motor weights and cancellation at matched scores.",
    "score_only": "Inspect seven score margins and tie order before proposing an effect on behavior.",
    "choice": "Compare physically possible histories, a sham and subsequent net payoff.",
    "rare": "Inspect the unusual signal combination against ordinary and matched historical cases.",
    "ordinary": "Review blind to ranking for overlooked conditional or external state.",
    "extinct": "Inspect the last living observation for lost opportunities and competing causes.",
    "no_eligible": "Review age coverage and rank eligibility.",
    "missing": "Reconcile missing evidence before interpreting change.",
}


def _review(study, tick, panel, previous):
    """Exhaustive signal flags, plus independent background draws within each wave."""
    def descriptor(row):
        return tuple(row[k] for k in SIGNALS)

    counts = Counter(descriptor(row) for row in panel.values() if row["status"] == "sampled")
    groups = defaultdict(list)
    for key, row in panel.items():
        reason = row["status"]
        if reason == "sampled":
            if row["action"]:
                reason = "choice"
            elif row["score"]:
                reason = "score_only"
            elif row["hidden"]:
                reason = "hidden_only"
            else:
                reason = "rare" if counts[descriptor(row)] == 1 else "ordinary"
        elif reason == "extinct" and previous and previous[key]["status"] == "extinct":
            continue  # First observed terminal state already has a review draw.
        groups[reason].append(row)

    def rank(row):
        key = row["origin"]
        return sha256(f"{PROTOCOL}/{study}/{tick}/{key}".encode()).digest(), key

    for reason, rows in sorted(groups.items()):
        limit = (len(rows)+9)//10 if reason in ("ordinary", "extinct") else len(rows)
        yield dict(tick=tick, reason=reason, population=len(rows), selected=limit,
                   follow_up=FOLLOW_UP[reason], cases=sorted(rows, key=rank)[:limit])


def profile(*, study, assignments, ticks, observations):
    """Reduce a complete sealed grid of one W32 observation per origin and tick."""
    if not isinstance(study, str) or not study.strip():
        raise ValueError("missing study identity")
    origins = _ids(assignments, "origin")
    schedule = _ids(ticks, "tick")
    index = {t: {} for t in schedule}
    assigned = set(origins)
    for row in observations:
        _validate(row)
        key, tick = row["origin"], row["tick"]
        if key not in assigned or tick not in index or key in index[tick]:
            raise ValueError("duplicate or unassigned observation")
        index[tick][key] = dict(row)

    waves, changes, review = [], [], []
    previous = None
    continuity = _Continuity()
    for tick in schedule:
        if index[tick].keys() != assigned:
            raise ValueError("incomplete wave, use an explicit missing record")
        panel = {key: index[tick][key] for key in origins}
        for row in panel.values():
            continuity.observe(row)
        counts = Counter(row["status"] for row in panel.values())
        wave = dict(tick=tick, assigned=len(origins), **{k: counts[k] for k in STATUSES})
        wave.update({k: sum(row.get(k, False) for row in panel.values()) for k in SIGNALS})
        wave["joint_opportunities"] = _opportunities(panel)
        waves.append(wave)
        if previous is not None:
            changes.append(dict(start=waves[-2]["tick"], end=tick, **_changes(previous, panel)))
        review.extend(_review(study, tick, panel, previous))
        previous = panel
    records = [index[tick][origin] for tick in schedule for origin in origins]
    return dict(schema=PROTOCOL, study=study, assigned=len(origins), waves=waves, changes=changes,
                input_sha256=digest([PROTOCOL, study, records]), review=review,
                execution_authority=False, learning="NOT_ASSESSED",
                scope="Descriptive fixed-time samples per origin. Artificial 64-update replay. "
                      "Individual turnover, exposure and extinction can change the profile.")


def archive_plan():
    """Return the predetermined cohort and schedule without reading any outcomes."""
    arms = csv.DictReader(io.StringIO(_read(ASSIGNMENTS).decode("ascii")))
    origins = [int(a["seed"]) for a in arms if a["arm"] == "self"]
    return dict(study=ARCHIVE_STUDY, assignments=origins, ticks=[2382, 57596])


def archive_waves():
    """Emit complete, checked observation waves in chronological order."""
    plan = archive_plan()
    lost = {}
    for name, tick in zip(("unselected", "longitudinal"), plan["ticks"], strict=True):
        rows = list(_archive_wave(name, tick, plan["assignments"], lost))
        yield tick, name + "/data/main.jsonl", rows


def build():
    """Project the paired early/late archival sample with zero world execution."""
    rows = (probe for _, _, wave in archive_waves() for probe in wave)
    return dict(profile(**archive_plan(), observations=rows),
                sources=dict(PINS), replay_sha256={str(t): h for t, h in REPLAYS.items()})


def markdown(result):
    """Compact human projection. Exact review cases remain available in the JSON record."""
    lines = ["## Longitudinal observations", "", result["scope"], "",
             "| Absolute tick | Assigned | Extinct | No eligible | Missing | Sampled | "
             "Nonempty | Self-link | Input to loop | Motor path | Exposed | Hidden | Scores | Choice |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    columns = ("tick", "assigned", "extinct", "no_eligible", "missing", "sampled", "nonempty",
               "active_loop", "input_to_loop", "motor_path", "exposed", *EFFECTS)
    for row in result["waves"]:
        lines.append("| " + " | ".join(str(row[k]) for k in columns) + " |")
    lines.extend(["", "Exposed counts nonempty circuits with different oldest and adjacent readings. "
                  "Hidden, scores and choice count paired differences after 64 common artificial "
                  "updates. No learning verdict follows from these counts.", "",
                  "| Tick | Exposed with motor path | Also hidden difference | Also score difference | "
                  "Also choice difference |", "|---:|---:|---:|---:|---:|"])
    for row in result["waves"]:
        values = [row["joint_opportunities"][k] for k in ("motor_path", *EFFECTS)]
        lines.append(f"| {row['tick']} | " + " | ".join(map(str, values)) + " |")
    for c in result["changes"]:
        path = c["signals"]["motor_path"]
        common = c["signals"]["hidden"]["comparable"]
        lines.extend(["", f"From tick {c['start']} to {c['end']}, {c['paired_samples']} origins "
                      f"supplied both samples. {c['changed_uid']} changed UID. {common} had a "
                      "diagnostic exposure at both times. An input path through "
                      f"a self-link to unequal motor weights appeared in {len(path['appeared'])} "
                      f"and disappeared in {len(path['disappeared'])} paired samples. "
                      f"{c['newly_extinct']} additional populations went extinct."])
    lines.extend(["", "Proposed read-only reviews", "", "| Tick | Reason | Draw | Follow-up |",
                  "|---:|---|---:|---|"])
    for r in result["review"]:
        lines.append(f"| {r['tick']} | {r['reason']} | {r['selected']}/{r['population']} "
                     f"| {r['follow_up']} |")
    return "\n".join(lines)
