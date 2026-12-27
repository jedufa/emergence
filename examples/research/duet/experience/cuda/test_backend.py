"""Portable launcher protocol tests. Test programs stand in for both executables."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import backend as b
else:
    import backend as b


GPU = {"uuid": "GPU-f00d", "temperature.gpu": 65, "compute_cap": "7.5", "memory.free": 8192}
CASES = b._controls(513, 131)
PROGRAM = """#!/usr/bin/env python3
import os, sys
gpu = sys.argv[0].endswith("runner")
if gpu:
    assert sys.argv[1:] in [["--k", str(k)] for k in (1, 8, 32)]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-f00d"
else:
    assert len(sys.argv) == 1
rows = sys.stdin.read().splitlines()
if gpu and len(rows) > int(os.environ.get("TEST_DUET_WIDTH", 8192)):
    sys.exit(75)
if gpu and os.environ.get("TEST_DUET_EXIT"):
    print("diagnostic", file=sys.stderr)
    sys.exit(int(os.environ["TEST_DUET_EXIT"]))
for line in rows:
    fields = line.split()
    marked = int(fields[1] != "0")
    metrics = [fields[5], 1050, 3, 1, 1, 0, 0, 1, 0, 1,
               marked, marked, marked, 0, 2, 2, 0, marked, marked,
               marked * int(fields[3] == "1"), 1, fields[6], 500, 2, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 17, 10000000000000000000, 42]
    if gpu and os.environ.get("TEST_DUET_MISMATCH"):
        metrics[-1] += 1
    if gpu and os.environ.get("TEST_DUET_INVALID"):
        metrics.pop()
    print(*fields, *metrics)
"""


class BackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.gpu, self.cpu = self.work / "runner", self.work / "reference"
        for path in (self.gpu, self.cpu):
            path.write_text(PROGRAM)
            path.chmod(0o700)
        self.session = b.Session(self.gpu, self.cpu, {"width": 7, "gpu": GPU},
                                 total=len(CASES), width=7, k=32)

    def test_deep_controls_and_archived_mismatch(self):
        cases = b._historical_controls()
        self.assertEqual(len(cases), 4)
        self.assertEqual([r["removed"] for r in cases.values()], [365, 1308, 0, 0])
        self.assertEqual(sum(r["altered"] for r in cases.values()), 9741)
        self.assertEqual(sum(r["changed"] for r in cases.values()), 29911)
        with patch.object(b, "_device", return_value=GPU):
            with self.assertRaisesRegex(ValueError, "GPU/CPU mismatch"):
                b._check_history(self.session)
        self.assertTrue((self.work / "mismatch.csv").exists())

    def test_plan_canonical_bounds_duplicates(self):
        plan = self.work / "plan"
        plan.write_text("0 00 04 4  4294967295 57600 14400\n")
        self.assertEqual(b.read_plan(plan), ["0 0 4 4 4294967295 57600 14400"])
        for bad in ("", "1 0 0 1 4 2", "0 0 -1 0 0 1 2", "0 0 0 0 0 0 1",
                    "0 0 0 0 4294967296 1 1", "1 3 2 0 1 4 5", "1 2 3 5 1 2 3",
                    "1 0 0 0 1 57601 1", "1 0 0 0 1 1 14401",
                    CASES[0] + "\n0" + CASES[0], CASES[0] + "\n1 1 1 1 1 1 1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan.write_text(bad + "\n")
                b.read_plan(plan)

    def test_payload_schema_and_accounting(self):
        payload, _, _, _ = b._execute(self.session, CASES)
        b.validate(CASES, payload)
        self.assertEqual(b.world_ticks(payload), 644*len(CASES))
        lines = payload.splitlines(keepends=True)
        for bad in (payload[:-1], payload + b"\n", payload[1:], b"".join(lines[:-1]),
                    b"".join([lines[0], *lines[:0:-1]])):
            with self.assertRaises(ValueError):
                b.validate(CASES, bad)
        for key, value in (("marks", "1"), ("active", "513"), ("dev_ticks", "2"),
                           ("changed", "1"), ("entry_hash", str(2**64)),
                           ("removed", "1"), ("native_mutations", "-1"), ("paid", "01")):
            fields = lines[1].split(b",")
            fields[b.COLUMNS.index(key)] = value.encode()
            with self.subTest(key=key), self.assertRaises(ValueError):
                b.validate(CASES[:1], b.HEADER + b",".join(fields))

    def test_extinction_without_challenge(self):
        fields = dict.fromkeys(b.COLUMNS, 0)
        fields.update(zip(b.INPUT, CASES[0].split()))
        fields.update(dev_ticks=17, dev_decisions=300, entry_hash=903, final_hash=903)
        payload = b.HEADER + (",".join(map(str, fields.values())) + "\n").encode()
        b.validate(CASES[:1], payload)
        self.assertEqual(b.world_ticks(payload), 17)

    @patch.object(b, "_device", return_value=GPU)
    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    @patch.object(b, "_builder")
    def test_tuning_and_checked_production(self, builder, _device):
        builder.return_value.build.return_value = (self.gpu, self.cpu)
        with patch.object(b, "_check_history") as check:
            session, metadata = b.prepare(self.work, 0, 2, CASES)
            check.assert_called_once_with(session)
        builder.return_value.build.assert_called_once_with(self.work, "sm_75")
        self.assertEqual(metadata["width"], 2)
        self.assertIn(metadata["k"], (8, 32))
        self.assertEqual({r["stage"] for r in metadata["tuning"]},
                         {"parity", "screen", "confirm"})
        for i in range(0, len(CASES), 2):
            cases = CASES[i:i+2]
            payload = b.run_batch(session, cases, i)
            b.validate(cases, payload)
            last = metadata["last_batch"]
            self.assertEqual(last["world_ticks"], 644*len(cases))
            self.assertEqual(last["cpu_spot"] is not None, i in (0, 6))

    @patch.object(b, "_device", return_value=GPU)
    def test_oom_preserves_chunk_and_order(self, _device):
        with patch.dict(os.environ, TEST_DUET_WIDTH="2"):
            payload = b.run_batch(self.session, CASES, 0)
        b.validate(CASES, payload)
        self.assertEqual(self.session.metadata["width"], 7)
        self.assertEqual(self.session.width, 1)
        self.assertEqual([x["width"] for x in self.session.metadata["last_batch"]["calls"]
                          if x.get("oom")], [7, 3])
        with patch.dict(os.environ, TEST_DUET_WIDTH="0"), self.assertRaises(b.OutOfMemory):
            b.run_batch(self.session, CASES, 0)

    @patch.object(b, "_device", return_value=GPU)
    def test_no_fallback_and_failure_files(self, _device):
        with patch.dict(os.environ, TEST_DUET_EXIT="7"), self.assertRaisesRegex(RuntimeError, "exited 7"):
            b.run_batch(self.session, CASES, 0)
        self.assertEqual(self.session.width, 7)
        self.assertEqual((self.work / "failed-stderr.txt").read_text(), "diagnostic\n")
        with patch.dict(os.environ, TEST_DUET_INVALID="1"), self.assertRaises(ValueError):
            b.run_batch(self.session, CASES, 0)
        self.assertEqual((self.work / "failed-input.txt").read_text().splitlines(), CASES)
        self.assertTrue((self.work / "failed-stdout.txt").read_bytes())
        with patch.dict(os.environ, TEST_DUET_MISMATCH="1"), self.assertRaisesRegex(ValueError, "final_hash"):
            b.run_batch(self.session, CASES, 0)
        compare = (self.work / "mismatch.csv").read_text().splitlines()
        self.assertTrue(compare[1].startswith("GPU,") and compare[2].startswith("CPU,"))
        self.assertNotIn("last_batch", self.session.metadata)

    @patch.object(b, "_device", return_value=GPU)
    def test_calibration_rejects_mismatch(self, _device):
        with patch.dict(os.environ, TEST_DUET_MISMATCH="1"), self.assertRaisesRegex(ValueError, "GPU/CPU"):
            self.session.metadata["tuning"] = []
            b._tune(self.session, 128)

    def test_uuid_temperature_and_deadline(self):
        def temp(value):
            return {**GPU, "temperature.gpu": value}
        with patch.object(b, "_device", side_effect=[temp(83), temp(77), temp(75)]), \
                patch.object(b.time, "sleep") as sleep:
            self.assertEqual(b._sample(self.session, before=True)["temperature.gpu"], 75)
            self.assertEqual(sleep.call_count, 2)
        for sample in ({**GPU, "uuid": "GPU-dead"}, temp(88)):
            with patch.object(b, "_device", return_value=sample), self.assertRaises(RuntimeError):
                b._sample(self.session)
        self.session.deadline = 0
        with self.assertRaises(TimeoutError):
            b._execute(self.session, CASES)

    def test_visible_devices_selection(self):
        second = {**GPU, "uuid": "GPU-beef"}
        by_id = {"0": GPU, "1": second, GPU["uuid"]: GPU, second["uuid"]: second}
        with patch.object(b, "_device", side_effect=lambda i: by_id[str(i)]), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,0"):
            self.assertEqual(b._select(None), second)
            self.assertEqual(b._select(0), GPU)
            os.environ["CUDA_VISIBLE_DEVICES"] = second["uuid"]
            self.assertEqual(b._select(None), second)
            with self.assertRaises(RuntimeError):
                b._select(0)
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,-1,1"
            with self.assertRaises(RuntimeError):
                b._select(1)
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            with self.assertRaises(RuntimeError):
                b._select(None)
            del os.environ["CUDA_VISIBLE_DEVICES"]
            self.assertEqual(b._select(None), GPU)

    def test_device_query_uses_physical_id(self):
        row = "GPU-f00d, RTX, 535.1, 12.0, 16384, 8192, 68, 23\n"
        with patch.object(subprocess, "run") as query:
            query.return_value.stdout = row
            self.assertEqual(b._device(1)["uuid"], GPU["uuid"])
            self.assertEqual(query.call_args[0][0][:3], ["nvidia-smi", "-i", "1"])
            query.return_value.stdout = row + row
            with self.assertRaises(RuntimeError):
                b._device(0)


if __name__ == "__main__":
    unittest.main()
