"""A concurrent edit must not turn a stale checkpoint into a clean delta."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.assist import navigate as nav


class SnapshotStability(unittest.TestCase):
    def setUp(self):
        private = TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name) / "source"
        self.root.mkdir()
        self.saved = self.root.parent / "prior.json"
        self.next = self.root.parent / "next.json"
        self.handoff = self.root / nav.HANDOFF
        self.handoff.write_text("# Research\n\n**Next CPU priority.** Check controls.\n")
        self.study = self.root / "study.csv"
        self.study.write_text("before\n")
        self.roadmap = self.root / nav.ROADMAP
        self.roadmap.write_text("# Plan\n\n## Start here\n\nInspect the controls.\n")
        self.files = [self.handoff, self.study, self.roadmap]
        self.manifest = self.root / "SOURCE_MANIFEST.json"
        self.manifest.write_text(json.dumps({"files": [
            dict(path=path.name, sha256=nav.digest(path.read_bytes())) for path in self.files]}))
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--full", action="store_true")
        nav.register(self.parser.add_subparsers())

    def resume(self, *args):
        with patch.object(nav, "ROOT", self.root):
            return nav.resume(self.parser.parse_args(["resume", *map(str, args)]))

    def during_read(self, trigger, mutate, count=1):
        read = nav.Catalog.data
        calls = 0

        def intercepted(cat, name):
            nonlocal calls
            data = read(cat, name)
            if name == trigger.name:
                calls += 1
                if calls == count:
                    mutate()
            return data

        return patch.object(nav.Catalog, "data", intercepted)

    def test_same_size_edit_after_read_rejects_delta_and_rolling_save(self):
        self.resume("--save", self.saved)
        original = self.saved.read_bytes()

        def edit():
            before = self.study.stat()
            self.study.write_text("after!\n")
            # Keep the test deterministic even on coarse timestamp filesystems.
            os.utime(self.study, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))

        with self.during_read(self.study, edit), self.assertRaisesRegex(ValueError, "changed during snapshot"):
            self.resume("--restore", self.saved, "--delta", "--save", self.next)
        self.assertFalse(self.next.exists())
        self.assertEqual(self.saved.read_bytes(), original)
        self.assertEqual(self.resume("--restore", self.saved, "--delta")["modified"], ["study.csv"])

    def test_replacement_retaining_size_and_mtime_at_last_view(self):
        def replace():
            before = self.study.stat()
            new = self.root.parent / "temp"
            new.write_text("after!\n")
            os.utime(new, ns=(before.st_atime_ns, before.st_mtime_ns))
            new.replace(self.study)

        # The second roadmap read supplies the visible text after hashing.
        with self.during_read(self.roadmap, replace, 2), self.assertRaisesRegex(ValueError, "changed during snapshot"):
            self.resume("--save", self.saved)
        self.assertFalse(self.saved.exists())

    def test_deleted_and_reappearing_entries(self):
        self.resume("--save", self.saved)
        for change in (self.study.unlink, lambda: self.study.write_text("before\n")):
            with self.during_read(self.study, change), self.assertRaisesRegex(ValueError, "changed during snapshot"):
                self.resume("--restore", self.saved, "--delta")

    def test_archive_inventory_changed_after_open(self):
        with self.during_read(self.handoff, self.manifest.unlink), self.assertRaisesRegex(
                ValueError, "changed during snapshot"):
            self.resume("--save", self.saved)
        self.assertFalse(self.saved.exists())

    def test_index_changed_with_same_head_and_dirty_status(self):
        (self.root / ".git").mkdir()
        staged = [f"100644 {'a'*40} 0\t{path.name}\0" for path in self.files]

        def git(root, *args):
            return {("ls-files", "--stage", "-z"): "".join(staged),
                    ("rev-parse", "HEAD"): "b"*40 + "\n",
                    ("status", "--porcelain=v1", "--no-renames", "-z"): " M study.csv\0"}[args]

        with patch.object(nav, "git", git), self.during_read(self.study, staged.pop), self.assertRaisesRegex(
                ValueError, "changed during snapshot"):
            self.resume("--save", self.saved)
        self.assertFalse(self.saved.exists())

    def test_metadata_only_edit_between_reads_preserves_checkpoint(self):
        self.resume("--save", self.saved)
        before = self.study.stat()
        os.utime(self.study, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        result = self.resume("--restore", self.saved, "--delta", "--save", self.next)
        self.assertFalse(result["changed"])
        self.assertEqual(self.saved.read_bytes(), self.next.read_bytes())
        self.assertEqual(json.loads(self.next.read_bytes())["checkpoint"]["version"], 2)
