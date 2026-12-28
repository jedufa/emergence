"""Reproducible task payloads and a separate comparison of operator-supplied sessions."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from . import ROOT, encode, engineering, navigate, parser

DUP = ROOT/"examples/research/duet/experience/duplication"


def percent(before, after):
    return round(100*(before-after)/before, 2) if before else None


def usage(path):
    from tools.analysis.codex_session_efficiency import analyze_session
    r = analyze_session(path)
    totals = r["reported_final_session_usage"]
    keys = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")
    # Require explicit cumulative accounting. Missing measurements stay unknown.
    counts = {k: totals.get(k) for k in keys}
    if any(n is not None and (type(n) is not int or n < 0) for n in counts.values()):
        raise ValueError("invalid session counters")
    if None not in (counts["cached_input_tokens"], counts["input_tokens"]):
        counts["uncached_input_tokens"] = counts["input_tokens"] - counts["cached_input_tokens"]
        if counts["uncached_input_tokens"] < 0:
            raise ValueError("invalid cached input count")
    return dict(counts, tool_calls=r["tool_calls"], compactions=r["context_compactions"],
                searches_before_edit=r["searches_before_first_edit"])


def sessions(args):
    """Match complete, disjoint session files, without serializing transcripts."""
    seen, pairs, summed = set(), [], []
    identities = set()
    missing_id = 0
    for before, after in args.pair:
        counts = []
        for path in (before, after):
            h = hashlib.sha256()
            found = set()
            with path.open("rb") as stream:
                for raw in stream:
                    h.update(raw)
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and obj.get("type") == "session_meta":
                        meta = obj.get("payload") or {}
                        marker = meta.get("id") or meta.get("session_id")
                        if marker:
                            found.add(marker)
            if len(found)>1 or identities.intersection(found):
                raise ValueError("multiple or reused session identity")
            identities.update(found)
            missing_id += int(not found)
            sha = h.digest()
            if sha in seen:
                raise ValueError("duplicate session content")
            seen.add(sha)
            counts.append(usage(path))
        pairs.append(dict(before=counts[0], after=counts[1]))
    for side in ("before", "after"):
        summed.append({key: sum(p[side][key] for p in pairs)
                       for key in pairs[0][side]
                       if all(p[side].get(key) is not None for p in pairs)})
    changes = {key: percent(summed[0][key], summed[1][key])
               for key in summed[0].keys() & summed[1].keys()}
    return dict(pairs=len(pairs), before=summed[0], after=summed[1], reduction_pct=changes,
                missing_session_ids=missing_id, details=pairs if args.full else [],
                scope="Last reported cumulative counters only. Verify independent completed tasks, "
                      "acceptance, misses and retries separately. No allowance estimate.")


def git_remote(work, brief):
    """An isolated local target proves revision equality, without credentials or network."""
    local = work/"local"
    local.mkdir()
    def git(*args):
        return engineering.git(*args, root=local)
    git("init", "--quiet", "--initial-branch=main")
    git("init", "--quiet", "--bare", str(work/"remote.git"))
    git("remote", "add", "origin", str(work/"remote.git"))
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@users.noreply.github.com",
        "commit", "-qm", "fixture", "--allow-empty")
    ref = "refs/heads/main"
    revision = git("rev-parse", "HEAD")
    engineering.push_verified(local, ref, "new", revision)
    raw = revision+"\n"+git("ls-remote", "--refs", "origin", ref)+"\n"
    check = engineering.verify_branch(local, ref)
    ok = check["ok"] and check["sha"] == revision
    if not brief:
        return raw.encode(), check, ok
    receipt = work/"revision.json"
    detail = engineering.verify_branch(local, ref, full=True)
    response = engineering.verification_receipt(detail, receipt, True)
    saved = json.loads(receipt.read_bytes())
    ok = ok and saved["expected"] == saved["observed"] == revision and saved["ref"] == ref
    return raw.encode(), response, ok and response["ok"], check


def token_counts(rows, capture, vocabulary):
    """Count complete ordinary responses. No API and no model usage inference."""
    suffixes = (".before.txt", ".normal.json", ".after.json")
    files = [capture/(r["task"]+suffix) for r in rows for suffix in suffixes]
    proc = subprocess.run(["node", str(Path(__file__).with_name("output_tokens.mjs")),
                           vocabulary, *files], capture_output=True, timeout=90)
    if proc.returncode:
        raise ValueError("offline token count failed, verify local o200k_base file and Node installation")
    values = json.loads(proc.stdout)
    if len(values) != len(files) or not all(type(v) is int and v >= 0 for v in values):
        raise ValueError("invalid token counter output")
    for idx, row in enumerate(rows):
        before, normal, after = values[3*idx:3*idx+3]
        row.update(before_tokens=before, normal_tokens=normal, after_tokens=after,
                   token_reduction_pct=percent(before, after))


def science_tasks(call, check, birth_root):
    """Fixed scientific questions. Keep their denominators separate from the nine tasks."""
    delay = call("investigate", "delay")
    raw = (DUP/"delay/matched/data/summary.json").read_bytes()
    source = json.loads(raw)
    stats = ("positive", "negative", "tied", "difference_pp", "p", "adjusted", "passed")
    groups = ("early_losses", "entered", "survived", "novel", "cut",
              "both_fields", "both_flat_losses", "exceptions")
    correct = delay["ok"] and delay["founders"] == 96 and delay["assigned"] == 576
    for table, fields in (("groups", groups), ("tests", stats)):
        correct &= source[table].keys() == delay[table].keys() and len(delay[table]) == 6
        for key, row in source[table].items():
            correct &= all(delay[table][key][k] == row[k] for k in fields)
            if key.startswith("interaction"):
                correct &= row["histogram"] == delay["tests"][key]["histogram"]
    correct &= delay["pairs_sha256"] == source["sha256"]["pairs.csv"]
    check("matched", raw, delay, correct)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"notes.json"
        current = call("memory")
        call("memory","--save", path)
        delta = call("memory","--restore", path)
    check("memory", (encode(current)+"\n").encode(), delta,
          delta["changed"] is False and delta["revision"] == current["revision"]
          and {r["track"] for r in current["records"] if r["kind"] == "next"} == {"cpu","gpu"},
          current)
    if birth_root:
        brief = call("investigate","birth",birth_root,"--case",2297014846,174285)
        raw = (birth_root/"report.json").read_bytes()
        case, = brief["cases"]
        correct = (brief["ok"] and brief["historical"]
                   and hashlib.sha256(raw).hexdigest() == brief["report_sha256"]
                   and brief["summary"] == json.loads(raw)["summary"]
                   and case["endpoints"] == dict(sham=423, extra=443, cancel=0, reserve=0, escrow=453, refund=446)
                   and case["fields"]["tested"] == 4 and case["fields"]["all_six_match"] == 0
                   and case["stored_readings"] == {"tested":4,"switched":0}
                   and case["limits"] and any(
                       r["tick"] == 2248 and r["control_tick"] == 2247 and r["eligible"] == 0
                       and r["edited"] == 512 and r["control"] == 0 for r in case["exclusions"]))
        check("birth", raw, brief, correct)


def benchmark(args):
    """Exercise all nine operations on bounded public inputs or disposable fixtures."""
    if args.birth_root and not args.science:
        raise ValueError("--birth-root requires --science")
    out = args.capture
    if args.vocabulary and not out:
        raise ValueError("use --capture with --vocabulary to retain the measured responses")
    if out:
        if out.resolve().is_relative_to(ROOT):
            raise ValueError("capture outside the checkout")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows, science = [], []
    cli = parser()

    def call(*words):
        cfg = cli.parse_args(list(map(str, words)))
        return cfg.handler(cfg)

    def check(task, before, result, passed, normal_result=None, *, target=rows):
        normal = (encode(result if normal_result is None else normal_result)+"\n").encode()
        after = (encode(result)+"\n").encode()
        row = dict(task=task, check=bool(passed), before_bytes=len(before), normal_bytes=len(normal), after_bytes=len(after),
                   reduction_pct=percent(len(before), len(after)))
        if args.full:
            row.update(normal_sha256=hashlib.sha256(normal).hexdigest(),
                       before_sha256=hashlib.sha256(before).hexdigest(),
                       after_sha256=hashlib.sha256(after).hexdigest())
        if out:
            (out/(task+".before.txt")).write_bytes(before)
            (out/(task+".normal.json")).write_bytes(normal)
            (out/(task+".after.json")).write_bytes(after)
        target.append(row)

    base = None
    if args.baseline_ref:
        base = engineering.git("rev-parse", "--verify", "--end-of-options", args.baseline_ref+"^{commit}")

    def original(path):
        if not base:
            return path.read_bytes()
        return subprocess.check_output(["git", "show", base+":"+str(path.relative_to(ROOT))], cwd=ROOT)

    def grep(term, *paths):
        raw = subprocess.check_output(["git", "grep", "-i", "-n", "-F", term,
                                       *([base] if base else []), "--", *paths], cwd=ROOT)
        if not base:
            return raw
        # A tree search prefixes each line with the revision. Reproduce the
        # checkout command's output exactly, without charging that overhead.
        return b"".join(line.removeprefix((base+":").encode()) for line in raw.splitlines(True))

    resume = call("resume")
    live = navigate.current(original(ROOT/navigate.HANDOFF).decode()).encode()
    report = encode(resume["sections"])
    repeated = resume
    if args.incremental:
        with tempfile.TemporaryDirectory() as td:
            checkpoint = Path(td)/"resume.json"
            call("resume", "--save", checkpoint)
            repeated = call("resume", "--restore", checkpoint, "--delta")
            previous = json.loads(checkpoint.read_bytes())["checkpoint"]
            if previous["head"] != resume["head"] or previous["handoff_sha256"] != resume["sha256"]:
                raise ValueError("briefing changed during benchmark")
    same = not args.incremental or (not repeated["changed"] and repeated["cpu"] and repeated["gpu"]
                                   and not repeated.get("unavailable"))
    check("resume", live, repeated, same and any("CPU" in x["section"] for x in resume["sections"])
          and any(p.endswith("delay/README.md") for p in resume["pointers"])
          and "paired interaction" in report and "Previous live handoff" not in report
          and "Historical instruction" not in report, resume)
    # Compare against a literal search within the Duet research tree.
    hits = grep("signed harvest", "examples/research/duet/*.md")
    evidence = call("evidence", "signed harvest", "--limit", 1)
    check("evidence", hits, evidence, b"**57**" in hits and "57" in encode(evidence["evidence"])
          and "36" in encode(evidence["evidence"]) and "magnitude" in encode(evidence["possible_limits"]))
    grep_hits = grep("spare.hpp", "*.hpp", "*.cpp", "*.cu", "*.cuh")
    impact = call("code", "impact", str((DUP/"spare.hpp").relative_to(ROOT)), "--limit", 3)
    focused = call("code", "impact", str((DUP/"spare.hpp").relative_to(ROOT)), "--brief") if args.incremental else impact
    check("code", grep_hits, focused, b"genes_test.cpp" in grep_hits
          and engineering.CUDA+"genes_test.cpp" in focused["tests"]
          and (not args.incremental or (focused["indirect"] > 0 and
                                       focused["indirect"]+focused["direct"] == impact["consumer_count"])),
          impact)
    finding = call("analyze", "--published", "outcomes/polarity_vs_energy")
    tables = original(DUP/"population.csv")+original(DUP/"paired.csv")
    if tables != (DUP/"population.csv").read_bytes()+(DUP/"paired.csv").read_bytes():
        raise ValueError("publication changed between revisions")
    check("analyze", tables, finding, [finding[k] for k in
          ("assigned","left_survived","right_survived","wins","losses","ties")] == [192,37,1,36,0,156])

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        spec, reg = work/"spec.json", work/"registry"
        spec.write_text(encode(dict(name="fixture", backend="cpu", first=1200000001, stride=1009,
                                    founders=128, arms=["copy","sham"], contrasts=[["copy","sham"]])))
        job = ("experiment", spec, "--registry", reg)
        saved = call(*job)
        verified = call(*job, "--verify")
        folder = reg/"fixture"
        table = (folder/"assignments.csv").read_bytes()
        assignment = list(csv.DictReader(table.decode().splitlines()))
        check("experiment", spec.read_bytes()+table+(folder/"manifest.json").read_bytes(),
              [saved, verified],
              saved["manifest_sha256"] == verified["manifest_sha256"] and verified["assignments"] == 256
              and len({(r["seed"],r["arm"]) for r in assignment}) == 256)
        # Controlled trace fault. These are generated test rows, never actual device data.
        a, b = work/"a.csv", work/"b.csv"
        for path, error in ((a,0), (b,1)):
            path.write_text("seed,tick,agent,energy,terrain_cost\n"+"".join(
                f"3950000034,1,{i},{20+error*(1+i%3)},{1+i%3}\n" for i in range(108)))
        fault = call("diagnose", a, b)
        check("diagnose", a.read_bytes()+b.read_bytes(), fault,
              fault["first"]["key"]["tick"] == 1 and fault["first_observed_group"]["affected_agents"] == 108
              and fault["terrain_check"]["positive_cost_equals_energy_excess"] == 108)
        # One subsequent poll, after both users have seen the identical initial snapshot.
        root = work/"stage"
        root.mkdir()
        (root/".lock").touch()
        status = root/"status.json"
        status.write_text(json.dumps(dict(state="complete", completed=512, total=512,
                                          batches=2, world_ticks=6904810, physical_world_ticks=2106700,
                                          last_batch=dict(world_ticks=5914500, physical_ticks=1882045)), indent=2))
        snapshot = work/"previous.json"
        snapshot.write_text(encode(call("watch", root)))
        unchanged = call("watch", root, "--since", snapshot)
        brief = call("watch", root, "--since", snapshot, "--brief") if args.incremental else unchanged
        check("watch", status.read_bytes(), brief, brief["changed"] is False and not unchanged["changed"], unchanged)
        logs = work/"logs"
        tests = call("regress", "--suite", "overnight", "--logs", logs)
        verbose = (logs/"overnight.log").read_bytes()
        short = tests
        if args.incremental:
            short = call("regress", "--suite", "overnight", "--brief", "--logs", work/"focused")
            saved = json.loads((work/"focused/checks.json").read_bytes())
            assert_count = short["suites"]["overnight"] == saved["checks"][0]["tests"] == tests["checks"][0]["tests"]
        check("regress", verbose, short, tests["ok"] and short["ok"] and tests["checks"][0]["tests"] >= 10
              and b"OK" in verbose and (not args.incremental or assert_count), tests)
        check("release", *git_remote(work, args.incremental))
    if args.science:
        from functools import partial
        science_tasks(call, partial(check, target=science), args.birth_root)
    if args.vocabulary:
        token_counts(rows+science, out, args.vocabulary)
    total = {}
    for unit in (("bytes", "tokens") if args.vocabulary else ("bytes",)):
        for phase in ("before", "normal", "after"):
            key = phase+"_"+unit
            total[key] = sum(row[key] for row in rows)
        total["reduction_pct" if unit=="bytes" else "token_reduction_pct"] = percent(
            total["before_"+unit], total["after_"+unit])
    result = dict(ok=all(r["check"] for r in rows+science), tasks=rows, baseline_ref=base,
                  total=total, incremental=args.incremental,
                  encoding="o200k_base" if args.vocabulary else None,
                  metric="Fixed response payloads. Normal is the default view. Incremental assumes an existing "
                         "briefing and status snapshot. No inference about model usage.")
    if args.science:
        result.update(science=science, science_scope="Reported separately. Full registered summary vs six tests "
                      "and descriptive checks, full reviewed notes vs unchanged revision, and optionally "
                      "one named birth vs the historical report. Other cases still require separate review.")
    if out:
        (out/"report.json").write_text(encode(result)+"\n")
    return result


def register(subparsers):
    p = subparsers.add_parser("benchmark", help="compare nine bounded workflows offline")
    p.add_argument("--science", action="store_true", help="also check published scientific questions separately")
    p.add_argument("--birth-root", type=Path, help="optionally include the private historical replay in --science")
    p.add_argument("--incremental", action="store_true", help="also measure repeated lookups and brief success paths")
    p.add_argument("--vocabulary", type=Path, help="local o200k_base.tiktoken for optional offline token counts")
    p.add_argument("--baseline-ref", help="read the four public source baselines at this Git revision")
    p.add_argument("--capture", type=Path, help="new directory for exact before/after outputs")
    p.set_defaults(handler=benchmark)
    p = subparsers.add_parser("sessions", help="compare actual cumulative usage in local Codex JSONL sessions")
    p.add_argument("--pair", nargs=2, type=Path, metavar=("BEFORE", "AFTER"), action="append", required=True)
    p.set_defaults(handler=sessions)
