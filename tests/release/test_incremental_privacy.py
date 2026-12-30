"""Incremental and full publication checks must agree on every decision."""
import hashlib
import json
import subprocess

import pytest

from tools.release import privacy_guard as guard


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], stderr=subprocess.PIPE, text=True
    ).strip()


def commit(root, message):
    git(root, "add", "-A")
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


def manifest(root):
    paths = sorted(["sample.txt", "tools/release/privacy-exceptions.json",
                    "tools/release/historical-privacy-exceptions.json"])
    rows = [{"path": p, "sha256": hashlib.sha256((root / p).read_bytes()).hexdigest()}
            for p in paths]
    (root / "SOURCE_MANIFEST.json").write_text(json.dumps({"files": rows}))


@pytest.fixture
def reviewed(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q", "--initial-branch=main")
    git(tmp_path, "config", "user.name", "fixture")
    git(tmp_path, "config", "user.email", "123+fixture@users.noreply.github.com")
    release = tmp_path / "tools/release"
    release.mkdir(parents=True)
    (release / "privacy-exceptions.json").write_text('{"findings": []}')
    (release / "historical-privacy-exceptions.json").write_text("{}")
    (tmp_path / "sample.txt").write_text("reviewed")
    manifest(tmp_path)
    tip = commit(tmp_path, "baseline")
    monkeypatch.setattr(guard, "REVIEWED_COMMIT", tip)
    result = guard.inspect(tmp_path, full=True)
    assert result["status"] == "PASS"
    assert result["reused_commits"] == result["reused_files"] == 0
    monkeypatch.setattr(guard, "REVIEW_SEAL", result["review_seal"])
    return tmp_path


def compare(root, status):
    fast = guard.inspect(root)
    full = guard.inspect(root, full=True)
    assert full["status"] == status
    for key in ("status", "files", "commits", "reviewed_exact_exceptions", "findings"):
        assert fast[key] == full[key]
    return fast


def test_reuse_and_current_bytes_even_with_regenerated_manifest(reviewed):
    result = compare(reviewed, "PASS")
    assert result["reused_commits"] == 1
    assert result["reused_files"] == result["files"]
    (reviewed / "sample.txt").write_text("changed")
    assert compare(reviewed, "FAIL")["findings"][0]["rule"] == "manifest_mismatch"
    manifest(reviewed)
    commit(reviewed, "benign edit")
    result = compare(reviewed, "PASS")
    assert result["commits"] == 2 and result["reused_commits"] == 1
    assert result["reused_files"] == result["files"] - 2
    (reviewed / "sample.txt").write_text("synthetic" + "@gmail.com")
    manifest(reviewed)
    assert compare(reviewed, "FAIL")["findings"][0]["rule"] == "personal_email"
    assert guard.inspect(reviewed, check_history=False)["status"] == "FAIL"


@pytest.mark.parametrize("change", ["tip", "seal", "policy", "historical", "scanner"])
def test_failed_verification_never_credits_the_checkpoint(reviewed, change, monkeypatch):
    if change == "tip":
        monkeypatch.setattr(guard, "REVIEWED_COMMIT", "0" * 40)
    elif change == "seal":
        monkeypatch.setattr(guard, "REVIEW_SEAL", "0" * 64)
    elif change == "scanner":
        monkeypatch.setattr(guard, "__file__", str(reviewed / "sample.txt"))
    else:
        prefix = "historical-" if change == "historical" else ""
        policy = reviewed / f"tools/release/{prefix}privacy-exceptions.json"
        policy.write_bytes(policy.read_bytes() + b"\n")
        manifest(reviewed)
    result = compare(reviewed, "PASS")
    assert result["reused_commits"] == result["reused_files"] == 0


def test_side_history_survives_deletion_and_merge_resolution(reviewed):
    git(reviewed, "switch", "-qc", "side")
    leak = reviewed / "transient.txt"
    leak.write_text("synthetic" + "@gmail.com")
    bad = commit(reviewed, "transient finding")
    leak.unlink()
    commit(reviewed, "remove transient file")
    git(reviewed, "switch", "-q", "main")
    assert compare(reviewed, "FAIL")["findings"][0]["commit"] == bad
    git(reviewed, "merge", "--no-ff", "--no-commit", "side")
    (reviewed / "copied.zip").write_bytes((reviewed / "sample.txt").read_bytes())
    merge = commit(reviewed, "new path in merge resolution")
    git(reviewed, "branch", "-d", "side")
    result = compare(reviewed, "FAIL")
    assert {f.get("commit") for f in result["findings"]} == {None, bad, merge}
    assert "unreviewed_binary_or_large_file" in {f["rule"] for f in result["findings"]}


def test_detached_identity_and_mode_changes_are_always_checked(reviewed):
    git(reviewed, "switch", "--detach", "-q")
    git(reviewed, "config", "user.email", "test" + "@gmail.com")
    path = reviewed / "sample.txt"
    path.unlink()
    path.symlink_to("reviewed")
    bad = commit(reviewed, "same bytes as a symbolic link")
    result = compare(reviewed, "FAIL")
    assert result["reused_commits"] == 1
    assert {f["rule"] for f in result["findings"]} == {
        "commit_identity", "non_regular_file", "symlink_or_submodule"
    }
    assert any(f.get("commit") == bad for f in result["findings"])


def test_partial_history_cannot_receive_credit(reviewed):
    (reviewed / ".git/shallow").write_text(guard.REVIEWED_COMMIT + "\n")
    with pytest.raises(ValueError, match="complete clone"):
        guard.inspect(reviewed)
    assert guard.inspect(reviewed, check_history=False)["reused_files"] == 0


def test_grafts_and_replacements_cannot_mask_unreviewed_history(reviewed):
    grafts = reviewed / ".git/info/grafts"
    grafts.write_text(guard.REVIEWED_COMMIT + "\n")
    with pytest.raises(ValueError, match="grafts"):
        guard.inspect(reviewed)
    grafts.unlink()
    (reviewed / "sample.txt").write_text("synthetic" + "@gmail.com")
    bad = commit(reviewed, "bad history")
    git(reviewed, "replace", bad, guard.REVIEWED_COMMIT)
    findings = compare(reviewed, "FAIL")["findings"]
    assert any(f["rule"] == "unexpected_ref_namespace" for f in findings)
    assert any(f.get("commit") == bad and f["rule"] == "personal_email" for f in findings)


def test_historical_exception_never_allows_current_content(reviewed, monkeypatch):
    sample = reviewed / "sample.txt"
    data = b"synthetic" + b"@gmail.com"
    finding, = guard.content_findings(sample.name, data)
    policy = reviewed / "tools/release/historical-privacy-exceptions.json"
    policy.write_text(json.dumps({
        "historical_findings": [dict(finding, reason="synthetic history only")]
    }))
    sample.write_bytes(data)
    manifest(reviewed)
    commit(reviewed, "historical example")
    sample.write_text("reviewed")
    manifest(reviewed)
    tip = commit(reviewed, "remove example")
    monkeypatch.setattr(guard, "REVIEWED_COMMIT", tip)
    monkeypatch.setattr(guard, "REVIEW_SEAL", guard.inspect(reviewed, full=True)["review_seal"])
    assert compare(reviewed, "PASS")["reused_commits"] == 3
    sample.write_bytes(data)
    manifest(reviewed)
    assert compare(reviewed, "FAIL")["findings"] == [finding]
