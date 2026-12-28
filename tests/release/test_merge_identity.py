"""Public history must keep every author private, including on hosted merges."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.release.privacy_guard import inspect


class MergePrivacy(unittest.TestCase):
    def test_service_is_only_a_merge_committer(self):
        protected = "123+fixture@users.noreply.github.com"
        service = "noreply@github.com"
        personal = "fixture" + "@gmail.com"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)

            def git(*args, author=protected, committer=protected, name="fixture"):
                env = dict(os.environ, GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL=author,
                           GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=committer)
                return subprocess.check_output(["git", "-C", work, *args], env=env,
                                               stderr=subprocess.PIPE, text=True).strip()

            git("init", "-q", "--initial-branch=main")
            policy = root / "tools/release/privacy-exceptions.json"
            policy.parent.mkdir(parents=True)
            policy.write_text(json.dumps({"findings": []}))
            (root / "SOURCE_MANIFEST.json").write_text(json.dumps({"files": [{
                "path": policy.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
            }]}))
            git("add", ".")
            tree = git("write-tree")
            parents = [git("commit-tree", tree, "-m", label) for label in ("one", "two", "three")]
            for author, committer, name, count, ok in (
                    (protected, service, "GitHub", 2, True),
                    (protected, protected, "fixture", 1, True),
                    (personal, service, "GitHub", 2, False),
                    (service, service, "GitHub", 2, False),
                    (protected, personal, "GitHub", 2, False),
                    (protected, service, "fixture", 2, False),
                    (protected, service, "GitHub", 1, False),
                    (protected, service, "GitHub", 3, False)):
                with self.subTest(name=name, parents=count, expected=ok):
                    args = [x for p in parents[:count] for x in ("-p", p)]
                    head = git("commit-tree", tree, *args, "-m", "fixture", author=author,
                               committer=committer, name=name)
                    git("update-ref", "HEAD", head)
                    result = inspect(root)
                    self.assertEqual(result["findings"], [] if ok else [
                        {"rule": "commit_identity", "commit": head}])
                    self.assertEqual(result["commits"], count + 1)
