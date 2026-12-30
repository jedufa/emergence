"""Run focused checks and prepare, publish or verify an exact Git revision."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from . import ROOT, encode

DUET = "examples/research/duet/"
CUDA = DUET + "experience/cuda/"
PYTHON = (sys.executable, "-BS")
# These two suites import the installed campaign dependencies (including CPU PyTorch).
CAMPAIGN_PYTHON = (sys.executable, "-B")
MANIFESTS = ("MANIFEST.in", "SOURCE_MANIFEST.json")
# Explicit commands only. No shell or commands from logs, plans or filenames.
SUITES = {
    "retrospect": (".", (*PYTHON, "-m", "unittest", "discover", "-v",
                         "-s", DUET+"eimf/retrospect", "-t", ".")),
    "assist": (".", (*PYTHON, "-m", "unittest", "discover", "-v", "-s", "tests/assist")),
    "overnight": (CUDA+"overnight", (*PYTHON, "-m", "unittest", "-v", "test_run")),
    "archive": (CUDA, (*PYTHON, "verify.py", "--jobs", "3", "--integration")),
    "production": (CUDA, (*PYTHON, "test_production.py", "-v")),
    "controller": (CUDA, (*PYTHON, "test_campaign.py", "-v")),
    "backend": (CUDA, (*PYTHON, "test_backend.py", "-v")),
    "d4": (".", (*PYTHON, "-m", "unittest", "-v",
                 "examples.research.duet.d4.test_review", "examples.research.duet.d4.test_evidence",
                 "examples.research.duet.d4.test_functional", "examples.research.duet.d4.test_paired",
                 "examples.research.duet.d4.test_replication", "examples.research.duet.d4.test_pressure",
                 "examples.research.duet.d4.test_portability", "examples.research.duet.d4.test_temporal",
                 "examples.research.duet.d4.test_admission",
                 "examples.research.duet.d4.test_archive",
                 "examples.research.duet.d4.expansion.test_alternating",
                 "examples.research.duet.d4.test_alternation",
                 "examples.research.duet.d4.test_isolated_loop",
                 "examples.research.duet.d4.test_held_loop",
                 "examples.research.duet.d4.test_pressure_archive",
                 "examples.research.duet.d4.test_transfer288",
                 "examples.research.duet.d4.test_exceptional",
                 "examples.research.duet.d4.test_control_fields",
                 "examples.research.duet.d4.test_origins",
                 "examples.research.duet.d4.test_segregation",
                 "examples.research.duet.d4.test_reachable",
                 "examples.research.duet.d4.test_latent",
                 "examples.research.duet.d4.test_realized")),
    "lifetime": (".", (*PYTHON, "-m", "unittest", "discover", "-v",
                       "-s", DUET+"autopilot/lifetime", "-t", ".")),
    "autopilot": (DUET+"autopilot", (*PYTHON, "verify.py")),
    "admission": (CUDA+"overnight", (*CAMPAIGN_PYTHON, "-m", "unittest", "-v", "test_launch")),
    "budget": (CUDA, (*CAMPAIGN_PYTHON, "-m", "pytest", "-q", "-o", "addopts=", "--color=no", "test_budget_campaign.py")),
    "consult": (DUET+"autopilot", (*PYTHON, "-m", "unittest", "discover", "-v", "-s", "consult")),
    "panels": (".", (*PYTHON, DUET+"experience/duplication/panel_audit.py")),
    "delay": (".", (*PYTHON, DUET+"experience/duplication/delay/matched/test_matched.py")),
    "inheritance": (".", (*PYTHON, DUET+"experience/verify_inheritance_studies.py", "--section", "memory")),
    "genes": (CUDA, ("g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=2", "genes_test.cpp")),
    "cpu": (".", (sys.executable, "-B", "tools/release/validate_cpu.py")),
}
QUICK = ("assist", "overnight", "panels", "autopilot")


def git(*args, root=ROOT, timeout=60):
    if any(os.getenv(k) for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                  "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_NAMESPACE")):
        raise ValueError("unset Git target overrides before using this command")
    proc = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=timeout,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if proc.returncode:
        # Do not expose remote URLs, credentials or hook output.
        raise ValueError(f"git {args[0]} failed (exit {proc.returncode})")
    return proc.stdout.decode().rstrip("\n")


def changed(ref):
    base = git("rev-parse", "--verify", "--end-of-options", ref+"^{commit}")
    tracked = git("diff", "--no-renames", "--name-only", "-z", base, "--")
    others = git("ls-files", "-z", "--others", "--exclude-standard")
    return sorted(set(filter(None, (tracked+others).split("\0"))))


def select(paths):
    suites, unknown = set(), []
    for path in paths:
        if path.endswith(("/spare.hpp", "/genes.hpp", "/genes_test.cpp", "/linkage/rows.hpp")):
            suites.add("genes")
        if path in ("AGENTS.md", "ROADMAP.md"):
            suites.update(("assist","cpu"))
        elif path.startswith(("tools/assist/", "tests/assist/")) or path in ("tools/eiel.py", "CHATGPT_HANDOFF.md"):
            suites.add("assist")
        elif path.startswith(CUDA):
            suites.update(("overnight", "backend", "production", "controller"))
            if path.endswith((".cu", ".cuh", ".cpp", ".hpp", ".h")) or path in {
                    CUDA+file for file in ("archive.json", "archive_test.py", "verify.py", "integration_test.py",
                                          "backend.py", "build.py")}:
                suites.add("archive")
            if path.startswith(CUDA+"overnight/") or path.endswith(("vector4_provider.py", "five_hour.py", "budget_campaign.py", "budget_manifest.py", "test_budget_campaign.py", "five_hour_plan.py", "five_hour_analysis.py")):
                suites.update(("admission", "budget"))
        elif path.startswith(DUET+"eimf/"):
            suites.update(("assist", "retrospect"))
        elif path.startswith(DUET+"d4/"):
            suites.update(("assist", "autopilot", "d4", "lifetime", "cpu"))
        elif path.startswith(DUET+"autopilot/"):
            suites.update(("autopilot", "consult", "assist"))
            if path.startswith(DUET+"autopilot/lifetime/"):
                suites.add("lifetime")
        elif path.startswith(DUET+"experience/"):
            suites.update(("panels", "inheritance", "assist"))
            if path.startswith(DUET+"experience/duplication/delay/"):
                suites.add("delay")
        elif path in MANIFESTS:
            suites.add("assist")
        elif path.startswith(("tools/release/", "tests/release/")):
            suites.update(("assist", "cpu"))
        else:
            unknown.append(path)
    return sorted(suites), unknown


def run_suite(name, logdir=None, full=False):
    folder, command = SUITES[name]
    try:
        with tempfile.TemporaryDirectory() as work:
            args = (*command, "-o", str(Path(work)/"genes")) if name == "genes" else command
            env = dict(os.environ)
            # Do not count test fixtures as real operator commands.
            env.pop("EIEL_ASSIST_METRICS", None)
            env.pop("PYTEST_ADDOPTS", None)
            if name in ("admission", "budget"):
                env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            job = subprocess.run(args, cwd=ROOT/folder, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=1800)
            data, code = job.stdout, job.returncode
            if name == "genes" and not code:
                test = subprocess.run([args[-1]], cwd=work, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=180)
                data, code = data+test.stdout, test.returncode
    except FileNotFoundError:
        data, code = b"required executable or suite directory missing", 127
    except subprocess.TimeoutExpired as exc:
        data, code = (exc.stdout or b"")+b"\nsuite timeout", 124
    lines = data.decode(errors="replace").splitlines()
    # Native wrappers may run multiple unittest groups. An empty or entirely
    # skipped group is insufficient even when another group passed.
    groups = re.split(rb"^Ran (\d+) tests? in ", data, flags=re.MULTILINE)
    counts, skipped = [], []
    for count, output in zip(groups[1::2], groups[2::2]):
        counts.append(int(count))
        skip = re.search(rb"^OK \([^)]*skipped=(\d+)", output, re.MULTILINE)
        skipped.append(int(skip[1]) if skip else 0)
    if name == "budget":
        # These are pytest functions, not unittest.TestCase methods.
        summary = lines[-1] if lines else ""
        passed = re.search(r"\b(\d+) passed\b", summary)
        omitted = re.search(r"\b(\d+) skipped\b", summary)
        skipped = [int(omitted[1]) if omitted else 0]
        counts = [(int(passed[1]) if passed else 0) + skipped[0]]
    expects_tests = name not in ("cpu", "panels", "inheritance", "genes")
    ok = (code == 0 and (not expects_tests or bool(counts))
          and all(n > k for n, k in zip(counts, skipped)))
    if name in ("admission","budget"):
        ok = ok and sum(counts) >= 2 and not sum(skipped) and "deselected" not in lines[-1]
    if name == "genes":
        ok = ok and bool(lines and re.match(r"[1-9]\d* differential births passed\b", lines[-1]))
    result = dict(suite=name, ok=ok, exit=code, bytes=len(data),
                  sha256=hashlib.sha256(data).hexdigest())
    if counts:
        result["tests"] = sum(counts) - sum(skipped)
    if sum(skipped):
        result["skipped"] = sum(skipped)
    if not ok and code == 0:
        result["incomplete"] = "Missing, empty, deselected or insufficient checks."
    if name == "archive":
        for marker in (b"18/18 CPU archive comparisons passed", b"9 cooperative host comparisons passed",
                       b"Simulated rehearsal passed, 512 rows, two launches", b"Host checks passed for"):
            if marker not in data:
                result["ok"] = ok = False
                result["incomplete"] = "Missing host or archive verification"
                break
    if name == "genes" and ok:
        result["result"] = lines[-1]
    if logdir:
        with (logdir/(name+".log")).open("xb") as log:
            log.write(data)
    if full:
        result.update(cwd=folder, command=command, output=lines)
    elif not ok:
        result["failure"] = [s[:180] for s in lines if s.startswith(("FAIL:", "ERROR:"))][:3]
        result["tail"] = [s[:200] for s in lines[-6:]]
    return result


def _receipt(path, result):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("use a new receipt outside the checkout")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        out.write(encode(result)+"\n")


def regress(args):
    if args.brief and (not args.logs or args.full or args.plan):
        raise ValueError("brief regressions require --logs and exclude --full and --plan")
    suites = list(dict.fromkeys(args.suite or []))
    paths = (changed(args.changed) if args.changed else []) + (args.path or [])
    unmapped = []
    if paths:
        selected, unmapped = select(paths)
        suites.extend(x for x in selected if x not in suites)
    if unmapped and "cpu" not in suites:
        suites.append("cpu")
    if not suites:
        suites = list(QUICK)
    result = dict(suites=suites, paths=len(paths), unmapped_count=len(unmapped),
                  unmapped=unmapped if args.full else unmapped[:8],
                  coverage="Selected checks only. Native, dynamic and unregistered paths may need additional tests.")
    if args.plan:
        return result
    if args.logs:
        logs = args.logs.resolve()
        if logs == ROOT or ROOT in logs.parents:
            raise ValueError("use a new log directory outside the repository")
        logs.mkdir(parents=True, mode=0o700)
    checks = [run_suite(s, args.logs, args.full) for s in suites]
    result.update(checks=checks, ok=all(r["ok"] for r in checks))
    if args.logs:
        _receipt(args.logs/"checks.json", result)
    if args.brief and result["ok"] and not unmapped and not any(r.get("skipped") for r in checks):
        return dict(ok=True, suites={r["suite"]: r.get("tests", "checked") for r in checks})
    return result


def prepare():
    # update_manifest reads the tracked WORKTREE. Refuse mixed or partial snapshots.
    if git("diff", "--name-only", "-z") or git("ls-files", "-u"):
        raise ValueError("unstaged or unmerged paths would mix snapshots")
    staged = git("diff", "--cached", "--name-only", "-z")
    if not staged:
        raise ValueError("stage the reviewed changes first")
    if any((ROOT/p).is_symlink() or not (ROOT/p).is_file() for p in MANIFESTS):
        raise ValueError("expected regular manifest files")
    subprocess.run([*PYTHON, "tools/release/update_manifest.py"], cwd=ROOT,
                   check=True, capture_output=True, timeout=120)
    git("add", "--", *MANIFESTS)
    git("diff", "--cached", "--check")
    names = list(filter(None, git("diff", "--cached", "--name-only", "-z").split("\0")))
    return dict(index_tree=git("write-tree"), staged_count=len(names), staged=names[:10],
                untracked_count=len(list(filter(None, git("ls-files", "--others", "--exclude-standard", "-z").split("\0")))),
                next="Review staged diff and commit before publishing.")


def validate(history=False, cpu=False):
    from tools.release import privacy_guard
    if git("diff", "--name-only", "-z") or git("ls-files", "-u"):
        raise ValueError("unstaged or unmerged files")
    git("diff", "--check", "HEAD")
    tree = git("write-tree")
    privacy = privacy_guard.inspect(ROOT, check_history=history)
    clean = privacy["status"] == "PASS"
    checks = []
    if clean:
        for name in (*QUICK, *(("cpu",) if cpu else ())):
            checks.append(run_suite(name))
    if tree != git("write-tree") or git("diff", "--name-only", "-z"):
        raise ValueError("source changed during validation")
    return dict(ok=clean and all(c["ok"] for c in checks), tree=tree,
                history=history, files=privacy["files"], privacy=privacy["status"],
                commits=privacy["commits"], reused_commits=privacy["reused_commits"],
                reused_files=privacy["reused_files"],
                findings=privacy["findings"][:5], regressions=checks)


def branch_ref(branch, root=ROOT):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*", branch):
        raise ValueError("invalid branch name")
    ref = "refs/heads/"+branch
    git("check-ref-format", ref, root=root)
    return ref


def remote_head(ref, root=ROOT):
    lines = git("ls-remote", "--refs", "origin", ref, root=root).splitlines()
    if not lines:
        return "new"
    if len(lines) != 1 or lines[0].split()[1] != ref:
        raise ValueError("ambiguous remote reference")
    return lines[0].split()[0]


def destination(root):
    fetch = git("remote", "get-url", "--all", "origin", root=root).splitlines()
    push = git("remote", "get-url", "--push", "--all", "origin", root=root).splitlines()
    if fetch != push or len(fetch) != 1:
        raise ValueError("ambiguous origin or separate push destination")
    return fetch[0]


def github_repo(root):
    url = destination(root)
    match = re.fullmatch(r"(?:https://github[.]com/|(?:ssh://)?git@github[.]com[:/])"
                         r"([a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+?)(?:[.]git)?/?", url)
    if not match or any(p in (".", "..") for p in match[1].split("/")):
        raise ValueError("expected an unambiguous GitHub origin for CI")
    return match[1]


def push_verified(root, ref, expected, commit, original=None):
    """CAS publication with explicit ancestry check before a leased push."""
    if original is None:
        original = destination(root)
    if destination(root) != original:
        raise ValueError("origin changed after validation")
    if remote_head(ref, root) != expected:
        raise ValueError("remote moved or unexpected base")
    if expected != "new":
        if not re.fullmatch("[0-9a-f]{40,64}", expected):
            raise ValueError("expected a full SHA or new")
        git("merge-base", "--is-ancestor", expected, commit, root=root)
    if git("rev-parse", "HEAD", root=root) != commit:
        raise ValueError("HEAD moved after validation")
    # The lease closes the race between reading the branch and updating it.
    lease = "--force-with-lease="+ref+":"+("" if expected == "new" else expected)
    if destination(root) != original:
        raise ValueError("origin changed before publication")
    git("push", "--no-follow-tags", lease, "origin", commit+":"+ref, root=root, timeout=300)
    observed = remote_head(ref, root)
    if destination(root) != original or git("rev-parse","HEAD",root=root) != commit:
        raise ValueError("origin or HEAD moved during publication, verify delivery before retrying")
    return dict(ok=observed == commit, expected=commit, observed=observed, ref=ref)


def checks_for(commit, wait, branch):
    """Use the host's authenticated GitHub CLI. Only inspect the exact head."""
    from urllib.parse import quote
    repo = github_repo(ROOT)
    deadline = time.monotonic()+wait
    while True:
        job = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/validation.yml/runs?head_sha="+commit+
                              "&event=push&branch="+quote(branch, safe="")+"&per_page=100"], cwd=ROOT, capture_output=True, timeout=60)
        if job.returncode:
            raise ValueError("GitHub Actions lookup failed")
        payload = json.loads(job.stdout)
        runs = [r for r in payload["workflow_runs"] if r["head_sha"] == commit
                and r["name"] == "public source validation"
                and r["head_branch"] == branch and r["event"] == "push"
                and r["repository"]["full_name"].lower() == repo.lower()]
        complete = bool(runs) and all(r["status"] == "completed" for r in runs)
        if complete or time.monotonic() >= deadline:
            return dict(runs=[{k: r[k] for k in ("name","status","conclusion","html_url")} for r in runs],
                        ok=complete and payload["total_count"] == len(runs)
                        and all(r["conclusion"] == "success" for r in runs))
        time.sleep(min(10, max(0, deadline-time.monotonic())))


def verify_branch(root, ref, full=False):
    commit = git("rev-parse", "HEAD", root=root)
    remote = remote_head(ref, root)
    if git("rev-parse", "HEAD", root=root) != commit:
        raise ValueError("HEAD moved while checking remote")
    if not full and remote == commit:
        return dict(ok=True, sha=commit, ref=ref)
    return dict(ok=remote == commit, expected=commit, observed=remote, ref=ref)


def verification_receipt(result, path, brief):
    if path:
        _receipt(path, result)
    if brief and result["ok"]:
        return {"ok": True}
    return result


def release(args):
    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("use a source checkout rooted at the target repository")
    if args.operation == "prepare":
        return prepare()
    if args.operation == "validate":
        return validate(args.history, args.cpu)
    ref = branch_ref(args.branch)
    commit = git("rev-parse", "HEAD")
    if args.operation == "verify":
        if args.brief and (args.full or not args.receipt):
            raise ValueError("brief verification requires --receipt and excludes --full")
        original = destination(ROOT)
        result = verify_branch(ROOT, ref, args.full or args.ci or bool(args.receipt))
        if result.get("sha", result.get("expected")) != commit:
            raise ValueError("HEAD moved while checking remote")
        if result["ok"] and args.ci:
            result["ci"] = checks_for(commit, args.wait, args.branch)
            result["observed"] = remote_head(ref)
            result["ok"] = result["ci"]["ok"] and result["observed"] == commit
        if git("rev-parse", "HEAD") != commit or destination(ROOT) != original:
            raise ValueError("HEAD or origin moved while verifying the revision")
        return verification_receipt(result, args.receipt, args.brief)
    original = destination(ROOT)
    if git("status", "--porcelain") or git("rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("publication requires a clean checkout with history")
    if remote_head(ref) != args.expect:
        raise ValueError("unexpected upstream revision")
    checks = validate(history=True, cpu=args.cpu)
    if not checks["ok"]:
        return checks
    if git("status", "--porcelain") or checks["tree"] != git("rev-parse", commit+"^{tree}"):
        raise ValueError("validated tree changed")
    result = push_verified(ROOT, ref, args.expect, commit, original)
    result["validation"] = checks
    return result


def register(subparsers):
    p = subparsers.add_parser("regress", help="select and execute focused offline regression checks")
    p.add_argument("--suite", action="append", choices=tuple(SUITES))
    p.add_argument("--changed", metavar="REV")
    p.add_argument("--path", action="append", help="repository-relative changed path")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--brief", action="store_true", help="counts on success, requires --logs")
    p.add_argument("--logs", type=Path, help="new directory outside checkout for raw logs")
    p.set_defaults(handler=regress)
    p = subparsers.add_parser("release", help="prepare reviewed changes and verify delivery")
    commands = p.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "validate", "publish", "verify"):
        op = commands.add_parser(name)
        if name in ("validate", "publish"):
            op.add_argument("--cpu", action="store_true", help="include representative CPU release gate")
        if name == "validate":
            op.add_argument("--history", action="store_true")
        if name in ("publish", "verify"):
            op.add_argument("--branch", required=True)
        if name == "publish":
            op.add_argument("--expect", required=True, help="expected remote SHA, or new")
        if name == "verify":
            op.add_argument("--receipt", type=Path, help="new file outside checkout for exact branch and revisions")
            op.add_argument("--brief", action="store_true", help="return only success when the receipt matches")
            op.add_argument("--ci", action="store_true", help="also check GitHub Actions with gh")
            op.add_argument("--wait", type=int, default=0, help="maximum additional polling seconds")
    p.set_defaults(handler=release)
