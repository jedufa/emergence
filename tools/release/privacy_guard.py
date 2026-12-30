"""Fail closed on unreviewed public-source content; emits locations, never values."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess

PATTERNS = {
    "account_path": re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+(?:/|\b)"),
    "operator_mount": re.compile(r"/(?:data[0-9]*|volume[0-9]+)/(?:causyl|_permanent|emergence)[^\s]*"),
    "personal_email": re.compile(r"[A-Za-z0-9_.+\-]+@(?:gmail|hotmail|outlook|yahoo|protonmail)\.com", re.I),
    "private_ipv4": re.compile(r"(?<![\d.])(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)(?![\d.])"),
    "conversation_url": re.compile(r"https://chatgpt\.com/(?:g|c)/[^\s\"'<>]+"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    "provider_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{30,})\b"),
    "private_host_url": re.compile(r"(?:https?|ssh)://[^/\s\"']+\.local(?:[:/]|\b)"),
}
FORBIDDEN_SUFFIXES = {".zip", ".tar", ".gz", ".xz", ".pdf", ".docx", ".xlsx", ".png", ".jpg", ".jpeg", ".so", ".dll", ".dylib", ".pyc", ".o", ".sqlite", ".db", ".env"}
ALLOWED_IDENTITY = re.compile(r"(?:\d+\+)?[A-Za-z0-9-]+@users\.noreply\.github\.com\Z")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rules_for_line(value: str) -> tuple[str, ...]:
    return tuple(rule for rule, pattern in PATTERNS.items() if pattern.search(value))


def content_findings(name: str, data: bytes, *, manifest_rules=_rules_for_line) -> list[dict]:
    digest = sha(data)
    findings = []
    if Path(name).suffix.lower() in FORBIDDEN_SUFFIXES or b"\0" in data or len(data) > 2 * 1024**2:
        findings.append({"path": name, "line": 0, "rule": "unreviewed_binary_or_large_file", "sha256": digest})
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return findings + [{"path": name, "line": 0, "rule": "non_utf8", "sha256": digest}]
    for line, value in enumerate(text.splitlines(), 1):
        match = manifest_rules if name == "SOURCE_MANIFEST.json" and len(value) <= 512 else _rules_for_line
        for rule in match(value):
            findings.append({"path": name, "line": line, "rule": rule, "sha256": digest})
    return findings


@contextmanager
def historical_blobs(root: Path):
    """Read each requested object from a single Git subprocess."""
    with subprocess.Popen(
        ["git", "--no-replace-objects", "-C", str(root), "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        def read(oid: bytes) -> bytes:
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise RuntimeError("unexpected historical Git object")
            size = int(header[2])
            data = proc.stdout.read(size)
            if len(data) != size or proc.stdout.read(1) != b"\n":
                raise RuntimeError("incomplete historical Git object")
            return data
        try:
            yield read
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("historical Git object reader failed")


def finding_key(f: dict) -> tuple:
    return f["path"], f["line"], f["rule"], f["sha256"]


# Reviewed full scan. Never accept a cache or an attestation from the caller.
# See tools/assist/README.md for the independent verification procedure.
REVIEWED_COMMIT = "0d74b337080a7d7920a810e732cade15b324c026"
REVIEW_SEAL = "97d9db19bdbb17d8b575b69e459f3ccfbe626a0f0f26a7779b10b0597991fdca"


def _review_seal(commits, manifest_bytes, exceptions_bytes, historical_bytes):
    # Exclude just the result itself. Any change to the checker, including
    # decoding, identity or file type rules, requires fresh validation.
    source = Path(__file__).read_bytes()
    source = re.sub(rb'^REVIEW_SEAL = "[^"]*"$', b'', source, count=1, flags=re.M)
    inputs = (source, manifest_bytes, exceptions_bytes, historical_bytes,
              "\n".join(sorted(commits)).encode("ascii"))
    return sha(b"".join(hashlib.sha256(data).digest() for data in inputs))


def _verified_base(git, commits, exceptions_bytes, historical_bytes):
    if REVIEWED_COMMIT not in commits:
        return set(), {}
    covered = set(git("rev-list", REVIEWED_COMMIT).decode().splitlines())
    previous = git("show", REVIEWED_COMMIT + ":SOURCE_MANIFEST.json")
    if (not covered.issubset(commits) or
            _review_seal(covered, previous, exceptions_bytes, historical_bytes) != REVIEW_SEAL):
        return set(), {}
    hashes = {x["path"]: x["sha256"] for x in json.loads(previous)["files"]}
    hashes["SOURCE_MANIFEST.json"] = sha(previous)
    return covered, hashes


def inspect(root: Path, *, check_history: bool = True, full: bool = False) -> dict:
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(root), *args], stderr=subprocess.PIPE
        )

    exceptions_bytes = (root / "tools/release/privacy-exceptions.json").read_bytes()
    exceptions = json.loads(exceptions_bytes)
    allowed = {finding_key(x) for x in exceptions["findings"] if x.get("reason")}
    historical_path = root / "tools/release/historical-privacy-exceptions.json"
    historical_bytes = historical_path.read_bytes() if historical_path.is_file() else b"{}"
    historical = json.loads(historical_bytes)
    historical_allowed = {finding_key(x) for x in historical.get("historical_findings", []) if x.get("reason")}
    identity_policy = historical.get("historical_commit_identities", {})
    ids = identity_policy.get("commits", [])
    if (not isinstance(ids, list)
            or any(not isinstance(i, str) or not re.fullmatch(r"[0-9a-f]{40}", i) for i in ids)
            or len(ids) != len(set(ids)) or (ids and not identity_policy.get("reason"))):
        raise ValueError("invalid historical commit identity exception")
    identity_allowed = set(ids)
    manifest_bytes = (root / "SOURCE_MANIFEST.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = {x["path"]: x["sha256"] for x in manifest["files"]}
    tracked = [p for p in git("ls-files", "-z").decode().split("\0") if p]
    failures = []
    reviewed = 0
    seen = set()
    commits = []
    covered, previous = set(), {}
    if check_history:
        if git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise ValueError("history validation requires a complete clone")
        grafts = git("rev-parse", "--path-format=absolute", "--git-path", "info/grafts")
        if Path(grafts.decode().rstrip("\n")).exists():
            raise ValueError("history validation does not accept grafts")
        commits = git("rev-list", "--all", "HEAD").decode().splitlines()
        if not full:
            covered, previous = _verified_base(git, commits, exceptions_bytes, historical_bytes)

    # Historical inventories repeat many identical lines. Cache only the
    # matched rule names within this scan, never the line number or file hash.
    manifest_rules = lru_cache(maxsize=32768)(_rules_for_line)
    # Always hash the actual working file, even when Git reports it unchanged.
    # An exception is never inherited from a historical-only finding.
    exception_paths = {key[0] for key in allowed}
    reused = 0
    for name in tracked:
        path = root / name
        if path.is_symlink() or not path.is_file():
            failures.append({"path": name, "rule": "non_regular_file"}); continue
        data = path.read_bytes()
        digest = sha(data)
        if name != "SOURCE_MANIFEST.json" and expected.get(name) != digest:
            failures.append({"path": name, "rule": "manifest_mismatch"})
        if name not in exception_paths and previous.get(name) == digest:
            reused += 1
            continue
        for f in content_findings(name, data, manifest_rules=manifest_rules):
            key = finding_key(f)
            if key in allowed:
                reviewed += 1; seen.add(key)
            else:
                failures.append(f)
    if set(expected) != set(tracked) - {"SOURCE_MANIFEST.json"}:
        failures.append({"rule": "manifest_membership_mismatch"})
    refs = git("for-each-ref", "--format=%(refname)").decode().splitlines()
    if any(not r.startswith(("refs/heads/", "refs/remotes/origin/", "refs/tags/")) for r in refs):
        failures.append({"rule": "unexpected_ref_namespace"})
    if check_history:
        # A full pass over the exact same policy and graph witnessed all the
        # exceptions. A missing anchor forces a fresh pass.
        identity_seen = set(identity_allowed) if covered else set()
        historical_seen = set(historical_allowed) if covered else set()
        if covered:
            seen.update(allowed)
        scanned = set()
        # Seed only with regular files from the verified tree. Inspect every
        # entry of every uncovered commit, including merge results and other
        # refs. A rename changes the key, even if the blob is unchanged.
        if covered:
            for entry in git("ls-tree", "-r", "-z", REVIEWED_COMMIT).split(b"\0"):
                if entry:
                    meta, path = entry.split(b"\t", 1)
                    scanned.add((path.decode(), meta.split()[2]))
        with historical_blobs(root) as read_blob:
            for commit in commits:
                if commit in covered:
                    continue
                identity = git("show", "-s", "--format=%ae%x00%ce%x00%cn%x00%P", commit)
                author, committer, name, parents = identity.rstrip(b"\n").split(b"\0")
                # GitHub records its service as committer on two-parent PR merges.
                # This checks address privacy only. It does not authenticate a signature.
                service_merge = (name == b"GitHub" and committer == b"noreply@github.com"
                                 and len(parents.split()) == 2)
                if not ALLOWED_IDENTITY.fullmatch(author.decode()) or not (
                        service_merge or ALLOWED_IDENTITY.fullmatch(committer.decode())):
                    if commit in identity_allowed:
                        identity_seen.add(commit)
                    else:
                        failures.append({"rule": "commit_identity", "commit": commit})
                for entry in git("ls-tree", "-r", "-z", commit).split(b"\0"):
                    if not entry:
                        continue
                    meta, raw_name = entry.split(b"\t", 1)
                    mode, kind, oid = meta.split()
                    name = raw_name.decode()
                    if mode not in {b"100644", b"100755"} or kind != b"blob":
                        failures.append({"path": name, "rule": "symlink_or_submodule"})
                        continue
                    pair = (name, oid)
                    if pair in scanned:
                        continue
                    scanned.add(pair)
                    for f in content_findings(name, read_blob(oid), manifest_rules=manifest_rules):
                        key = finding_key(f)
                        if key in allowed:
                            seen.add(key)
                        elif key in historical_allowed:
                            historical_seen.add(key)
                        else:
                            failures.append({**f, "commit": commit})
        if identity_allowed - identity_seen:
            failures.append({"rule": "stale_historical_commit_identity_exceptions"})
        if historical_allowed - historical_seen:
            failures.append({"rule": "stale_historical_content_exceptions"})
    if allowed - seen:
        failures.append({"rule": "stale_privacy_exceptions"})
    report = {"status": "PASS" if not failures else "FAIL", "files": len(tracked),
              "commits": len(commits), "reviewed_exact_exceptions": reviewed,
              "reused_files": reused, "reused_commits": len(covered), "findings": failures}
    if (full and check_history and not failures and not git("status", "--porcelain")
            and git("rev-parse", "HEAD").decode().strip() == REVIEWED_COMMIT
            and set(commits) == set(git("rev-list", REVIEWED_COMMIT).decode().splitlines())):
        report["review_seal"] = _review_seal(
            commits, manifest_bytes, exceptions_bytes, historical_bytes
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--working-tree-only", action="store_true")
    mode.add_argument("--full", action="store_true", help="recheck all history without reuse")
    args = parser.parse_args()
    report = inspect(args.root.resolve(), check_history=not args.working_tree_only, full=args.full)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
