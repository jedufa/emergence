"""The reversal brief checks every archived origin without running the native world."""

import json
import unittest
from unittest.mock import patch

from tools.assist import encode, parser, reversal as view
from examples.research.duet.autopilot.lifetime.reversal import study


def read(*words):
    command = parser().parse_args(["investigate", "reversal", *map(str, words)])
    return command.handler(command)


class ReversalBrief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = view.bundle(view.ROOT)

    def test_read_only_default_and_controls(self):
        with patch("subprocess.run", side_effect=AssertionError("unexpected execution")), \
                patch.object(study, "verify", side_effect=AssertionError("unexpected replay")):
            result = read()
        self.assertTrue(result["ok"])
        self.assertLess(len(encode(result)), 3000)
        self.assertIn("fixed scores", result["scope"])
        for family, lost, n in (("level", 186, 70), ("order", 198, 58)):
            report = result["families"][family]
            self.assertEqual((report["lost"], report["tested"], report["assigned"]), (lost, n, 256))
            self.assertEqual(report["flags"], 0)
            self.assertEqual(report["excluded"], dict(structural=n-4, cue=3, scalar=1))
            self.assertEqual(report["pass_with_margins"], 0)
            self.assertEqual(report["bounds"]["gap_both"], 4)
            self.assertEqual(report["gaps"]["pairs"], 8 * n)
            self.assertEqual(report["informative"]["window_n"], 16 * n)
            held = result["calibration"][family]
            self.assertEqual(held["targets_met"], ["screen", "repeat_eight"])
            self.assertEqual(held["repeat_eight"], [100, 100, 0])
        self.assertEqual(result["calibration"]["level"]["screen_and_margins"], [12, 30, 0])
        self.assertEqual(result["calibration"]["order"]["paired"], [80, 94, 0])
        self.assertEqual(result["families"]["level"]["switch_seeds"], [1782673448])
        self.assertEqual(result["families"]["order"]["switch_seeds"], [])

    def test_cases_and_source_rows(self):
        case = read("--case", 1782673448)["case"]
        self.assertEqual(case["uid"], 166592)
        self.assertEqual(case["exclusion"], "scalar")
        self.assertEqual(case["scalar_certificate"]["maxima"], [2]*4)
        self.assertFalse(case["screen"])
        self.assertEqual(case["post"]["informative"], case["post"]["scrambled"])
        self.assertEqual(case["informative"]["net"], -2)
        self.assertEqual(case["probes"][0]["actions"], ["5555", "0000", "5555"])
        for source in case["sources"]:
            name, number = source.rsplit(":", 1)
            line = (view.ROOT / name).read_bytes().splitlines()[int(number)-1]
            self.assertEqual(json.loads(line)["seed"], case["seed"])
        lost = read("--case", 1791100349)["case"]
        self.assertEqual((lost["family"], lost["status"], lost["uid"]), ("order", "lost", None))
        self.assertNotIn("screen", lost)
        with patch.object(study, "verify") as replay:
            with self.assertRaisesRegex(ValueError, "unknown origin"):
                read("--case", 0, "--replay")
            replay.assert_not_called()

    def test_full_and_requested_replay(self):
        cmd = parser().parse_args(["--full", "investigate", "reversal"])
        self.assertTrue(cmd.full)
        summary = json.loads(self.data["data/summary.json"])
        with patch.object(study, "verify", return_value=summary) as replay:
            result = read("--full", "--case", 1782673448, "--replay")
        replay.assert_called_once_with(study.census.HERE / "data")
        self.assertIn("native assay replay", result["verification"])
        self.assertEqual(result["case"]["capture"]["agent"], "166592")
        self.assertEqual(result["families"]["level"]["branches"], summary["families"]["level"]["branches"])
        self.assertIn("repeated", result["calibration"]["reports"])

    def test_wrong_bytes_and_forged_inventories(self):
        directory = view.ROOT / view.PILOT
        source = view.ROOT / "SOURCE_MANIFEST.json"
        release = directory / "RELEASE.sha256"
        summary = directory / view.STUDY / "data/summary.json"
        altered = summary.read_bytes() + b" "
        original = view.read
        changed = {summary: altered}

        def mock_read(path, *args):
            return changed[path] if path in changed else original(path, *args)

        with patch.object(view, "read", side_effect=mock_read):
            with self.assertRaisesRegex(ValueError, "source manifest mismatch"):
                view.bundle(view.ROOT)
            old, new = view.digest(summary.read_bytes()), view.digest(altered)
            manifest = json.loads(source.read_bytes())

            def declare(path):
                name = path.relative_to(view.ROOT).as_posix()
                row = next(r for r in manifest["files"] if r["path"] == name)
                row.update(sha256=view.digest(changed[path]), bytes=len(changed[path]))
                changed[source] = encode(manifest).encode()

            declare(summary)
            with self.assertRaisesRegex(ValueError, "Autopilot release mismatch"):
                view.bundle(view.ROOT)
            changed[release] = release.read_bytes().replace(old.encode(), new.encode())
            declare(release)
            with self.assertRaisesRegex(ValueError, "frozen study changed"):
                view.bundle(view.ROOT)

    def test_inner_checks_survive_bad_receipts_and_partial_records(self):
        # Exercise semantic checks directly, after the outer file identity checks.
        with patch.object(study, "verify") as replay:
            for name, value, message in (
                    ("alt-order.sha256", b"bad", "alt census receipt"),
                    ("main-level.sha256", b"bad", "main census receipt"),
                    ("repeat-order.jsonl", b"", "repeated panel receipt"),
                    ("level-assay.jsonl", b"", "shorter")):
                with self.subTest(file=name), patch.object(view, "bundle",
                        return_value={**self.data, "data/"+name: value}):
                    with self.assertRaisesRegex(ValueError, message):
                        read("--replay")
            replay.assert_not_called()

    def test_changed_summary_case_and_calibration(self):
        data = self.data
        summary = json.loads(data["data/summary.json"])
        summary["families"]["level"]["flags"] += 1
        with patch.object(view, "bundle", return_value={**data, "data/summary.json": encode(summary)}):
            with self.assertRaisesRegex(ValueError, "raw totals"):
                read()
        origin = json.loads(data["data/level.jsonl"].splitlines()[105])
        record = json.loads(data["data/level-assay.jsonl"].splitlines()[105])
        gap = dict(record["probes"][0], both_correct=4)
        for corrupt in (dict(uid=99), dict(screen=True), dict(margins={}),
                        dict(probes=[gap, record["probes"][1]])):
            with self.assertRaises(ValueError):
                view.validate_case(study, "level", origin, dict(record, **corrupt), record["seed"])
        report = json.loads(data["data/repeat-held-out.json"])
        report["families"]["level"]["counts"]["one-shot"]["flags"] = 0
        with self.assertRaisesRegex(ValueError, "panel totals"):
            view.calibration({**data, "data/repeat-held-out.json": encode(report)}, False)


if __name__ == "__main__":
    unittest.main()
