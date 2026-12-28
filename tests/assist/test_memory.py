"""Reviewed science, adverse source changes and private incremental checkpoints."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import encode, memory


class ScientificMemory(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/"repo"
        self.checkpoint = self.root.parent/"saved.json"
        self.registry = self.root/memory.REGISTRY
        self.source = self.root/"study.csv"
        self.registry.parent.mkdir(parents=True)
        self.source.write_text("founders,alive\n4,1\n")
        (self.root/"SOURCE_MANIFEST.json").write_text(json.dumps({"files": [
            {"path": "study.csv", "sha256": memory.digest(self.source.read_bytes())}]}))
        self.rows = [self.row("pilot", "finding"), self.row("miss", "failure"),
                     self.row("exception", "contradiction"), self.row("caveat", "limitation"),
                     self.row("cpu-next", "next"), self.row("gpu-next", "next", "gpu")]
        self.publish()
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--full", action="store_true")
        memory.register(self.parser.add_subparsers(required=True))

    def row(self, key, kind, track="cpu"):
        return dict(id=key, kind=kind, track=track, confidence="case", text=key+" observation",
                    evidence=[dict(at="study.csv:2", sha256=memory.digest(self.source.read_bytes()))])

    def publish(self):
        self.registry.write_text(json.dumps(dict(schema=memory.SCHEMA, records=self.rows)))

    def call(self, *args, public=False):
        parsed = self.parser.parse_args(list(map(str, args)))
        with patch.object(memory, "ROOT", memory.ROOT if public else self.root):
            return parsed.handler(parsed)

    def test_published_review_verifies_both_tracks_and_primary_sources(self):
        brief = self.call("memory", public=True)
        expanded = self.call("--full", "memory", public=True)
        self.assertEqual(brief["revision"], expanded["revision"])
        records = {r["id"]: r for r in expanded["records"]}
        self.assertEqual({r["track"] for r in records.values() if r["kind"] == "next"}, {"cpu", "gpu"})
        self.assertEqual(records["balance-replication"]["kind"], "failure")
        self.assertEqual(records["timing-exception"]["kind"], "contradiction")
        self.assertIn("425,984", records["vector4"]["text"])
        for record in records.values():
            self.assertTrue(all(source["excerpt"] and source["sha256"] for source in record["evidence"]))

    def test_filter_retains_counterevidence(self):
        narrow = self.call("memory", "--topic", "not_found")
        self.assertEqual(narrow["matches"], [])
        self.assertEqual({r["id"] for r in narrow["records"]},
                         {"exception", "miss", "caveat", "cpu-next", "gpu-next"})
        self.assertEqual(self.call("memory", "--lookup", "pilot")["matches"], ["pilot"])
        with self.assertRaises(ValueError):
            self.call("memory", "--lookup", "bad-id")
        with self.assertRaisesRegex(ValueError, "complete briefing"):
            self.call("memory", "--topic", "pilot", "--save", self.checkpoint)
        self.assertFalse(self.checkpoint.exists())

    def test_restore_ignores_reformat_and_record_order(self):
        result = self.call("memory", "--save", self.checkpoint)
        self.assertEqual(self.checkpoint.stat().st_mode & 0o777, 0o600)
        self.rows.reverse()
        self.publish()
        delta = self.call("memory", "--restore", self.checkpoint)
        self.assertFalse(delta["changed"])
        self.assertEqual(delta["revision"], result["revision"])
        self.assertNotIn("records", delta)
        self.assertLess(len(encode(delta)), 200)

    def test_delta_preserves_removed_or_reclassified_negatives(self):
        self.call("memory", "--save", self.checkpoint)
        first = self.checkpoint.read_bytes()
        self.rows[1]["kind"] = "finding"
        self.rows[1]["text"] = "Updated after review."
        self.rows.pop(2)
        self.rows.append(self.row("followup", "hypothesis"))
        self.publish()
        new = self.checkpoint.with_name("next.json")
        delta = self.call("memory", "--restore", self.checkpoint, "--save", new)
        self.assertTrue(delta["changed"])
        self.assertEqual(delta["added"], ["followup"])
        self.assertEqual(delta["updated"], ["miss"])
        self.assertEqual(delta["prior_alerts"][0]["kind"], "failure")
        self.assertEqual(delta["removed"][0]["kind"], "contradiction")
        self.assertEqual([r["id"] for r in delta["records"]], ["followup", "miss"])
        self.assertFalse(self.call("memory", "--restore", new)["changed"])
        self.assertEqual(self.checkpoint.read_bytes(), first)

    def test_unreviewed_drift_blocks_checkpoint_then_reports_new_hash(self):
        self.call("memory", "--save", self.checkpoint)
        old = memory.digest(self.source.read_bytes())
        self.source.write_text(self.source.read_text()+"9,2\n")
        new = memory.digest(self.source.read_bytes())
        dest = self.checkpoint.with_name("next.json")
        stale = self.call("memory", "--restore", self.checkpoint, "--save", dest)
        self.assertFalse(stale["ok"])
        self.assertNotIn("records", stale)
        self.assertIn("exception", stale["source_drift"]["study.csv"]["records"])
        self.assertFalse(dest.exists())
        for row in self.rows:
            row["evidence"][0]["sha256"] = new
        self.publish()
        delta = self.call("memory", "--restore", self.checkpoint)
        self.assertEqual(delta["source_changes"], {"study.csv": [old, new]})
        self.assertEqual(len(delta["updated"]), len(self.rows))
        self.assertEqual(delta["source_only"], delta["updated"])
        self.assertEqual(delta["records"], [])
        self.assertEqual(delta["prior_alerts"], [])
        full = self.call("--full", "memory", "--restore", self.checkpoint)
        self.assertEqual(len(full["records"]), len(self.rows))

    def test_missing_unindexed_and_linked_citations(self):
        raw = self.source.read_bytes()
        self.source.unlink()
        self.assertFalse(self.call("memory")["ok"])
        hidden = self.root.parent/"outside.csv"
        hidden.write_bytes(raw)
        self.source.symlink_to(hidden)
        self.assertFalse(self.call("memory")["ok"])
        self.source.unlink()
        self.source.write_bytes(raw)
        (self.root/"SOURCE_MANIFEST.json").write_text('{"files":[{"path":"other","sha256":"test"}]}')
        self.assertFalse(self.call("memory")["ok"])

    def test_invalid_or_partial_review(self):
        for pointer in ("../outside.csv:1", "study.csv:4", "study.csv:0"):
            self.rows[0]["evidence"][0]["at"] = pointer
            self.publish()
            with self.assertRaises(ValueError):
                self.call("memory")
        self.rows[0]["evidence"][0]["at"] = "study.csv:2"
        self.rows.append(self.rows[0])
        self.publish()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.call("memory")
        self.rows.pop()
        self.rows.pop()
        self.publish()
        with self.assertRaisesRegex(ValueError, "both CPU and GPU"):
            self.call("memory")

    def test_private_exclusive_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.call("memory", "--save", self.root/"private.json")
        self.call("memory", "--save", self.checkpoint)
        with self.assertRaises(FileExistsError):
            self.call("memory", "--save", self.checkpoint)
        link = self.root.parent/"link.json"
        link.symlink_to(self.checkpoint)
        with self.assertRaises(ValueError):
            self.call("memory", "--restore", link)
        self.checkpoint.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private"):
            self.call("memory", "--restore", self.checkpoint)
        self.checkpoint.chmod(0o600)
        self.checkpoint.write_text(self.checkpoint.read_text().replace("pilot observation", "edited"))
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.call("memory", "--restore", self.checkpoint)
