"""Test exact export matching with synthetic identities, without private evidence."""
from hashlib import sha256
import json
import unittest

if __package__:
    from . import check_exports as ce
else:
    import check_exports as ce


class PrivateExports(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(job_id="a", snapshot_id="b", artifact_ids=["c"], count=1)).encode()
        self.r = dict(state="completed", audit_state="verified_complete",
                      export_sha256=sha256(self.raw).hexdigest(), summary={"count": 1})

    def test_exact_bytes(self):
        self.assertEqual(ce.check_export(self.r, self.raw), ("a", "b"))
        with self.assertRaisesRegex(ValueError, "export digest"):
            ce.check_export(self.r, self.raw + b"\n")

    def test_edited_projection(self):
        for changed in (True, 1.0, 2):
            self.r["summary"]["count"] = changed
            with self.assertRaisesRegex(ValueError, "projection differs"):
                ce.check_export(self.r, self.raw)

    def test_no_held_exports(self):
        self.r["state"] = "held"
        with self.assertRaisesRegex(ValueError, "no verified completion"):
            ce.check_export(self.r, self.raw)
