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


def git_remote(work):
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
    return raw.encode(), check, check["ok"] and check["sha"] == revision


def benchmark(args):
    """Exercise all nine operations on bounded public inputs or disposable fixtures."""
    out = args.capture
    if out:
        if out.resolve().is_relative_to(ROOT):
            raise ValueError("capture outside the checkout")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    cli = parser()

    def call(*words):
        cfg = cli.parse_args(list(map(str, words)))
        return cfg.handler(cfg)

    def check(task, before, result, passed):
        after = (encode(result)+"\n").encode()
        row = dict(task=task, check=bool(passed), before_bytes=len(before), after_bytes=len(after),
                   reduction_pct=percent(len(before), len(after)))
        if args.full:
            row.update(before_sha256=hashlib.sha256(before).hexdigest(),
                       after_sha256=hashlib.sha256(after).hexdigest())
        if out:
            (out/(task+".before.txt")).write_bytes(before)
            (out/(task+".after.json")).write_bytes(after)
        rows.append(row)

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
    check("resume", live, resume, any("CPU" in x["section"] for x in resume["sections"])
          and any(p.endswith("delay/README.md") for p in resume["pointers"])
          and "paired interaction" in report and "Previous live handoff" not in report
          and "Historical instruction" not in report)
    # Compare against a literal search within the Duet research tree.
    hits = grep("signed harvest", "examples/research/duet/*.md")
    evidence = call("evidence", "signed harvest", "--limit", 1)
    check("evidence", hits, evidence, b"**57**" in hits and "57" in encode(evidence["evidence"])
          and "36" in encode(evidence["evidence"]) and "magnitude" in encode(evidence["possible_limits"]))
    grep_hits = grep("spare.hpp", "*.hpp", "*.cpp", "*.cu", "*.cuh")
    impact = call("code", "impact", str((DUP/"spare.hpp").relative_to(ROOT)), "--limit", 3)
    check("code", grep_hits, impact, b"genes_test.cpp" in grep_hits
          and engineering.CUDA+"genes_test.cpp" in impact["tests"])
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
        check("watch", status.read_bytes(), unchanged, unchanged["changed"] is False)
        logs = work/"logs"
        tests = call("regress", "--suite", "overnight", "--logs", logs)
        verbose = (logs/"overnight.log").read_bytes()
        check("regress", verbose, tests, tests["ok"] and tests["checks"][0]["tests"] >= 10 and b"OK" in verbose)
        check("release", *git_remote(work))
    before = sum(r["before_bytes"] for r in rows)
    after = sum(r["after_bytes"] for r in rows)
    result = dict(ok=all(r["check"] for r in rows), tasks=rows, baseline_ref=base,
                  total=dict(before_bytes=before, after_bytes=after, reduction_pct=percent(before, after)),
                  metric="UTF-8 response bytes for fixed questions. Negative means larger. No inference about model usage.")
    if out:
        (out/"report.json").write_text(encode(result)+"\n")
    return result


def register(subparsers):
    p = subparsers.add_parser("benchmark", help="compare nine bounded workflows offline")
    p.add_argument("--baseline-ref", help="read the four public source baselines at this Git revision")
    p.add_argument("--capture", type=Path, help="new directory for exact before/after outputs")
    p.set_defaults(handler=benchmark)
    p = subparsers.add_parser("sessions", help="compare actual cumulative usage in local Codex JSONL sessions")
    p.add_argument("--pair", nargs=2, type=Path, metavar=("BEFORE", "AFTER"), action="append", required=True)
    p.set_defaults(handler=sessions)
