"""Fail closed on unreviewed public-source content; emits locations, never values."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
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


def content_findings(name: str, data: bytes) -> list[dict]:
    digest = sha(data)
    findings = []
    if Path(name).suffix.lower() in FORBIDDEN_SUFFIXES or b"\0" in data or len(data) > 2 * 1024**2:
        findings.append({"path": name, "line": 0, "rule": "unreviewed_binary_or_large_file", "sha256": digest})
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return findings + [{"path": name, "line": 0, "rule": "non_utf8", "sha256": digest}]
    for line, value in enumerate(text.splitlines(), 1):
        for rule, pattern in PATTERNS.items():
            if pattern.search(value):
                findings.append({"path": name, "line": line, "rule": rule, "sha256": digest})
    return findings


@contextmanager
def historical_blobs(root: Path):
    """Read each requested object from a single Git subprocess."""
    with subprocess.Popen(
        ["git", "-C", str(root), "cat-file", "--batch"],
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


def inspect(root: Path, *, check_history: bool = True) -> dict:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)
    exceptions = json.loads((root / "tools/release/privacy-exceptions.json").read_text())
    allowed = {finding_key(x) for x in exceptions["findings"] if x.get("reason")}
    historical_path = root / "tools/release/historical-privacy-exceptions.json"
    historical = json.loads(historical_path.read_text()) if historical_path.is_file() else {}
    historical_allowed = {finding_key(x) for x in historical.get("historical_findings", []) if x.get("reason")}
    identity_policy = historical.get("historical_commit_identities", {})
    ids = identity_policy.get("commits", [])
    if (not isinstance(ids, list)
            or any(not isinstance(i, str) or not re.fullmatch(r"[0-9a-f]{40}", i) for i in ids)
            or len(ids) != len(set(ids)) or (ids and not identity_policy.get("reason"))):
        raise ValueError("invalid historical commit identity exception")
    identity_allowed = set(ids)
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    expected = {x["path"]: x["sha256"] for x in manifest["files"]}
    tracked = [p for p in git("ls-files", "-z").decode().split("\0") if p]
    failures = []
    reviewed = 0
    seen = set()
    for name in tracked:
        path = root / name
        if path.is_symlink() or not path.is_file():
            failures.append({"path": name, "rule": "non_regular_file"}); continue
        data = path.read_bytes()
        if name != "SOURCE_MANIFEST.json" and expected.get(name) != sha(data):
            failures.append({"path": name, "rule": "manifest_mismatch"})
        for f in content_findings(name, data):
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
    commits = []
    if check_history:
        commits = git("rev-list", "--all", "HEAD").decode().splitlines()
        identity_seen = set()
        historical_seen = set()
        scanned = set()
        # A path/object pair has identical contents in every referencing commit.
        # Inspect it once, while still checking mode and blob kind in every tree.
        with historical_blobs(root) as read_blob:
            for commit in commits:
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
                    for f in content_findings(name, read_blob(oid)):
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
    return {"status": "PASS" if not failures else "FAIL", "files": len(tracked), "commits": len(commits), "reviewed_exact_exceptions": reviewed, "findings": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--working-tree-only", action="store_true")
    args = parser.parse_args()
    report = inspect(args.root.resolve(), check_history=not args.working_tree_only)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
