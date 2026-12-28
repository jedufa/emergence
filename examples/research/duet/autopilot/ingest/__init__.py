"""Read-only Duet vector4 terminal-trial audit. No simulator or GPU dependencies."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

SOURCE = "01c1711957de80642abbe95d0b4e9f46fb2bb135"
# First 8,192 canonical mixed cases from mission.panel(dry=True) at 57,600 + 14,400.
FULL_PLAN = "549aaa8b3f46acdcfae0caa86b9723092dd7c064ab1e5b92836493e49020a015"
FULL_CSV = "d7e50b38945334493b38a566a4b4ef49b6c47cee2e055d24ab73ee1f3b2abeb9"
COLUMNS = (
    "seed mode law intervention field prefix ticks dev_ticks dev_decisions dev_births "
    "dev_paid growths deletions point_changes up_attempts down_attempts eligible populated "
    "placed inherited lost entry_active width deep carriers marks removed active live_ticks "
    "decisions births paid altered joint packet_eligible switched changed loci copies "
    "mosaics native_mutations entry_hash final_hash"
).split()
HEADER = (",".join(COLUMNS) + "\n").encode("ascii")
STREAM = set((
    "executed_ticks peak_explicit_bytes available_bytes reserve_bytes per_slot_extra_bytes "
    "sm_count threads_per_sm threads_per_block development_blocks_per_sm challenge_blocks_per_sm "
    "pools launches development_ms challenge_ms generated_seed_ticks weather_bytes pool_slots "
    "development_roots challenge_windows extinct_roots extinct_siblings terminal_readbacks "
    "slot_exchanges transition_blocks retired_transition_blocks"
).split())
MIB = 1 << 20


class TrialError(ValueError):
    """Invalid or incomplete source. Messages exclude paths, seeds and raw rows."""


def _require(ok, message):
    if not ok:
        raise TrialError(message)


def _read(path, name, cap):
    try:
        _require(not path.is_symlink() and path.is_file(), f"missing regular file {name}")
        with path.open("rb") as f:
            data = f.read(cap + 1)
        _require(0 < len(data) <= cap, f"empty or oversized {name}")
        return data
    except OSError:
        raise TrialError(f"cannot read {name}") from None


def _object(data, name):
    def pairs(items):
        d = dict(items)
        _require(len(d) == len(items), f"duplicate key in {name}")
        return d

    def finite(token):
        value = float(token)
        _require(math.isfinite(value), f"nonfinite number in {name}")
        return value

    try:
        d = json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                       parse_float=finite, parse_constant=finite)
    except (ValueError, RecursionError):
        raise TrialError(f"invalid or incomplete {name}") from None
    _require(isinstance(d, dict), f"expected object in {name}")
    return d


def _verify_counts(r, line):
    def check(ok, group):
        _require(ok, f"inconsistent {group} at row {line}")

    e, d, b = r["entry_active"], r["dev_decisions"], r["dev_births"]
    check(1 <= r["dev_ticks"] <= r["prefix"] and 256 <= d <= 512*r["dev_ticks"]
          and max(b, r["dev_paid"]) <= d and e <= min(512, 256+b)
          and (not e or r["dev_ticks"] == r["prefix"]), "development")
    check(r["growths"] <= r["up_attempts"] and r["deletions"] <= r["down_attempts"]
          and r["up_attempts"]+r["down_attempts"] <= 2*b and r["point_changes"] <= 180*b
          and r["populated"] <= r["eligible"] <= r["growths"]
          and r["populated"] <= r["placed"] <= 5*r["populated"]
          and r["inherited"]+r["lost"] <= 180*b, "edits")
    check(3*r["deep"] <= r["width"] <= 6*e and max(r["deep"], r["carriers"]) <= e
          and r["carriers"] <= r["marks"] <= 180*r["carriers"]
          and r["marks"] <= r["inherited"]+r["placed"]
          and (r["mode"] or not (r["placed"] or r["inherited"] or r["lost"])), "entry")
    a, c, n = r["intervention"], r["decisions"], r["births"]
    check(r["removed"] <= r["marks"] and (a != 1 or r["removed"] == r["marks"])
          and (a in (1, 2, 3) or not r["removed"])
          and r["altered"] <= c and (a == 4 or not r["altered"]), "intervention")
    check(bool(e) == bool(r["live_ticks"]) and r["live_ticks"] <= r["ticks"]
          and e <= c <= 512*r["live_ticks"] and max(r["paid"], n) <= c
          and r["active"] <= min(512, e+n)
          and (not r["active"] or r["live_ticks"] == r["ticks"]), "challenge")
    check(r["joint"] <= 2*n and r["mosaics"] <= r["copies"] <= min(2*n, r["changed"])
          and r["changed"] <= r["switched"] <= r["packet_eligible"] <= 10*n
          and r["changed"] <= r["loci"] <= 20*r["changed"]
          and (r["law"] or not r["switched"]), "transmission")


def _parse(plan, stdout, csv):
    _require(plan.endswith(b"\n") and stdout.endswith(b"\n") and csv.endswith(b"\n"),
             "unfinished plan or terminal rows (missing LF)")
    _require(csv == HEADER + stdout.replace(b" ", b","), "CSV header or stdout mismatch")
    count = plan.count(b"\n")
    _require(1 <= count <= 8192, "plan must contain 1 to 8192 worlds")
    _require(stdout.count(b"\n") == count, "missing or extra terminal rows")
    roots, rows = {}, {}
    horizon = None
    for i, (case, line) in enumerate(zip(plan[:-1].split(b"\n"), stdout[:-1].split(b"\n")), 1):
        parts = line.split(b" ", len(COLUMNS))
        _require(len(parts) == len(COLUMNS) and all(0 < len(x) <= 20 and x.isdigit()
                 and (x == b"0" or x[0] != 48) for x in parts), f"invalid row {i}")
        _require(b" ".join(parts[:7]) == case, f"wrong world or order at row {i}")
        values = tuple(map(int, parts))
        _require(max(values[:40]) < 2**32 and max(values[40:]) < 2**64, f"overflow at row {i}")
        key = values[:7]
        seed, mode, law, action, field, prefix, ticks = key
        _require(mode <= 2 and max(law, action) <= 4 and 1 <= prefix <= 57600
                 and 1 <= ticks <= 14400, f"unsupported case at row {i}")
        _require(horizon in (None, (prefix, ticks)), f"mixed horizons at row {i}")
        horizon = prefix, ticks
        _require(key not in rows, f"duplicate world at row {i}")
        r = rows[key] = dict(zip(COLUMNS, values))
        _verify_counts(r, i)
        first = roots.setdefault((seed, mode, prefix), r)
        shared = COLUMNS[7:26] + COLUMNS[40:42] if r["entry_active"] else COLUMNS[7:]
        _require(all(first[k] == r[k] for k in shared), f"inconsistent shared prefix at row {i}")
    return rows, roots


def _work(rows, roots):
    extinct = sum(not r["entry_active"] for r in roots.values())
    skipped = sum(not r["entry_active"] for r in rows.values()) - extinct
    challenge = sum(r["live_ticks"] for r in rows.values())
    dev = sum(r["dev_ticks"] for r in roots.values())
    return dict(development_roots=len(roots), extinct_roots=extinct, extinct_siblings=skipped,
                terminal_readbacks=len(rows)-skipped, development_ticks=dev,
                challenge_ticks=challenge, executed_ticks=dev+challenge,
                logical_ticks=challenge+sum(r["dev_ticks"] for r in rows.values()))


def _stream(s, work, width, seeds, prefix, ticks):
    _require(s.keys() == STREAM, "stream.json schema mismatch")
    for key, value in s.items():
        valid = type(value) is int and 0 <= value < 2**64
        if key.endswith("_ms"):
            valid |= type(value) is float and math.isfinite(value) and value >= 0
        _require(valid, f"invalid stream counter {key}")
        if key in work:
            _require(value == work[key], f"stream disagrees with rows for {key}")
    n = s["pool_slots"]
    k, remainder = divmod(s["weather_bytes"]-8*n, 2048*min(n, seeds)) if n else (0, 1)
    peak = s["peak_explicit_bytes"]
    _require(2 <= n <= width+work["development_roots"] and 1 <= k <= 64 and not remainder
             and s["per_slot_extra_bytes"] == 32768 and peak == n*(502300+32768)+s["weather_bytes"]
             and s["reserve_bytes"] >= 768*MIB and peak+s["reserve_bytes"] <= s["available_bytes"],
             "invalid vector4 memory accounting")
    live = work["terminal_readbacks"]-work["extinct_roots"]
    full_blocks = work["development_roots"]*((prefix+k-1)//k) + live*((ticks+k-1)//k)
    _require(s["pools"] and s["launches"] and s["development_ms"]
             and s["transition_blocks"]+s["retired_transition_blocks"] == full_blocks
             and bool(s["challenge_windows"]) == bool(work["challenge_ticks"])
             and (not work["challenge_ticks"] or s["challenge_ms"])
             and 0 < s["generated_seed_ticks"] <= s["transition_blocks"]*k
             and s["threads_per_block"] == 256 and s["sm_count"]
             and all(0 < s[p+"_blocks_per_sm"]*256 <= s["threads_per_sm"]
                     for p in ("development", "challenge")), "invalid stream work or occupancy")
    return k


def _contrasts(rows, engineering):
    groups = defaultdict(list)
    missing = []
    for i, (key, r) in enumerate(rows.items(), 1):
        for axis, pos in (("law", 2), ("intervention", 3)):
            if key[pos] == 0:
                continue
            control = rows.get(key[:pos] + (0,) + key[pos+1:])
            if control is None:
                missing.append((i, axis))
            else:
                groups[axis, *key[1:4]].append((control, r))
    if missing and not engineering:
        i, axis = missing[0]
        raise TrialError(f"{len(missing)} missing control matches, first {axis} at row {i}")
    result = []
    if not engineering:
        for (axis, mode, law, action), pairs in sorted(groups.items()):
            live = [(c, r) for c, r in pairs if r["entry_active"]]
            outcomes = [0, 0, 0, 0]
            directions = defaultdict(lambda: [0, 0])
            markers = "changed" if axis == "law" else "altered" if action == 4 else "removed"
            for c, r in live:
                code = 2*bool(c["active"]) + bool(r["active"])
                outcomes[code] += 1
                if code in (1, 2):
                    directions[r["seed"]][code-1] += 1
            result.append(dict(axis=axis, mode=mode, law=law, intervention=action,
                               matched=len(pairs), prechallenge_extinct=len(pairs)-len(live),
                               live_pairs=len(live), live_seeds=len({r["seed"] for _, r in live}),
                               live_fields=len({r["field"] for _, r in live}),
                               zero_marker=sum(not r[markers] for _, r in live),
                               seeds_mixed=sum(bool(a and b) for a, b in directions.values()),
                               seeds_repeated_treated_only=sum(a >= 2 for a, b in directions.values()),
                               seeds_repeated_control_only=sum(b >= 2 for a, b in directions.values()),
                               both_dead=outcomes[0], treated_only_alive=outcomes[1],
                               control_only_alive=outcomes[2], both_alive=outcomes[3]))
    return dict(missing_control_matches=len(missing), comparisons=result)


def _coverage(rows):
    standard = {(m, law, action) for m in range(3)
                for law, action in [(0, 0), (2, 0), (0, 4)] + ([(0, 1), (0, 2)] if m else [])}
    panels = defaultdict(set)
    for seed, mode, law, action, field, _, _ in rows:
        panels[seed, field].add((mode, law, action))
    return dict(seed_field_groups=len(panels),
                complete_standard_panels=sum(standard <= p for p in panels.values()),
                standard_cases_absent=sum(len(standard-p) for p in panels.values()),
                nonstandard_cases=sum(len(p-standard) for p in panels.values()))


def _receipt(path, label, hashes, width, k, stream):
    d = _object(_read(Path(path), "diagnostic.json", 32*MIB), "diagnostic.json")
    records = d.get("measurements")
    _require(d.get("schema") == "duet_final_benchmark_v1" and "pending" not in d
             and d.get("status") in ("complete", "screen_only") and isinstance(records, list)
             and all(isinstance(m, dict) for m in records), "incomplete or unsupported diagnostic")
    found = [m for m in records if m.get("label") == label]
    _require(len(found) == 1, "expected one diagnostic measurement for trial folder name")
    m = found[0]
    expected = dict(variant="vector4", width=width, k=k, stream=stream,
                    plan_sha256=hashes["cases.txt"], output_sha256=hashes["results.csv"],
                    executed_ticks=stream["executed_ticks"], peak_explicit_bytes=stream["peak_explicit_bytes"])
    _require(all(type(m.get(key)) is type(v) and m[key] == v for key, v in expected.items())
             and all(type(m["stream"][key]) is type(v) for key, v in stream.items())
             and type(m.get("budget_mib")) is int
             and m["budget_mib"]*MIB >= stream["peak_explicit_bytes"], "diagnostic measurement mismatch")
    return d["status"]


def import_trial(folder, *, diagnostic=None, plan_sha256=None, output_sha256=None, engineering=False):
    """Validate a finished folder and return a serializable summary. Raise TrialError on failure."""
    folder = Path(folder)
    _require(folder.suffix.lower() != ".zip", "supply the trial directory, diagnostic ZIP lacks rows")
    _require(not folder.is_symlink() and folder.is_dir(), "expected a trial directory")
    caps = {"cases.txt": MIB, "stdout.txt": 8*MIB, "results.csv": 8*MIB, "stream.json": 65536}
    files = {name: _read(folder/name, name, cap) for name, cap in caps.items()}
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    if hashes["cases.txt"] == FULL_PLAN:
        _require(hashes["results.csv"] == FULL_CSV, "published full panel CSV mismatch")
    pinned = []
    for name, expected in (("cases.txt", plan_sha256), ("results.csv", output_sha256)):
        if expected is not None:
            _require(hashes[name] == expected, f"{name} digest differs from expected")
            pinned.append(name)
    rows, roots = _parse(files["cases.txt"], files["stdout.txt"], files["results.csv"])
    work = _work(rows, roots)
    seeds = len({key[0] for key in rows})
    prefix, ticks = next(iter(rows))[-2:]
    stream = _object(files["stream.json"], "stream.json")
    k = _stream(stream, work, len(rows), seeds, prefix, ticks)
    status = (_receipt(diagnostic, folder.name, hashes, len(rows), k, stream)
              if diagnostic is not None else None)
    return dict(schema="duet_vector4_summary_v1", source_contract=SOURCE, sha256=hashes,
                pinned_files=pinned, diagnostic_status=status, engineering_only=engineering,
                published_full_csv_match=hashes["results.csv"] == FULL_CSV,
                prefix=prefix, ticks=ticks, k=k, worlds=len(rows), seeds=seeds,
                fields=len({key[4] for key in rows}), work=work, coverage=_coverage(rows),
                **_contrasts(rows, engineering))
