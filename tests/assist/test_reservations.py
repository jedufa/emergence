"""Forward checks use published assignments even before their results exist."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples.research.duet.experience import verify_inheritance_studies as inventory
from tools.assist import research


class Reservations(unittest.TestCase):
    def test_exact_bounds_and_stride(self):
        bands = [
            (1647100013, 11801, 108), (1657100033, 11801, 108),
            (1667100077, 11801, 96), (1677100099, 11801, 96),
            (1687100119, 11801, 96), (1697100137, 11801, 96),
            (3260000047, 79031, 1637*8), (3400000247, 65537, 4000), (3700000001, 65537, 4000),
            *((k, 1, 4096*256 + 65536) for k in range(1900000000, 1960000000, 10000000)),
            *((k, 1, 1000000) for k in (2538000000, 2638000000, 2738000000)),
        ]
        # A nearby value outside these schedules should continue to the public inventory.
        with patch.object(inventory, "assignments", side_effect=LookupError("continue")):
            for first, step, count in bands:
                for key in (first, first+step*(count-1)):
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"scheduled identifier {key}"):
                        research.check_public({key})
                other = first+1 if step > 1 else first+count
                with self.subTest(other=other), self.assertRaisesRegex(LookupError, "continue"):
                    research.check_public({other})

    def test_fixed_gpu_all_tiers_and_cross_backend_field(self):
        # Calibration endpoints and last founder+field in each primary and
        # replication tier, from the frozen signed-copy assignment stream.
        endpoints = {3572690149, 4012432898, 1407265468, 1683802550,
                     1633202559, 4205356101, 4260560277, 2251401379,
                     2695144203, 3182307785, 2606643611, 1895653895,
                     1702408042, 1296162463}
        generate = research._fixed_gpu_keys

        def verify(previous):
            keys = generate(previous)
            self.assertEqual(len(keys), 248320)
            self.assertTrue(endpoints <= keys)
            self.assertNotIn(72548353, keys)  # first post-allocation draw
            return keys

        with tempfile.TemporaryDirectory() as work, patch.object(research, "_fixed_gpu_keys", verify):
            root = Path(work)
            spec = root/"spec.json"
            spec.write_bytes(research.encode(dict(name="fresh", backend="cpu", founders=2, stride=1,
                first=1200000001, field_first=1296162462, arms=["a", "b"], contrasts=[["a", "b"]])))
            args = Namespace(spec=spec, registry=root/"plans", verify=False, reserved=None)
            with self.assertRaisesRegex(ValueError, "1296162463 in fixed GPU allocation"):
                research.experiment(args)
            self.assertFalse((args.registry/"fresh").exists())

    def test_older_reservation_still_verifies_after_publication(self):
        path = research.DUP/"delay/matched/spec.json"
        spec = research.load(path)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            args = Namespace(spec=path, registry=root, verify=False, reserved=None)
            with self.assertRaisesRegex(ValueError, "scheduled identifier 1687100119"):
                research.experiment(args)
            target = root/spec["name"]
            target.mkdir()
            for name, blob in research.artifacts(spec).items():
                (target/name).write_bytes(blob)
            args.verify = True
            result = research.experiment(args)
            self.assertEqual(result["public_inventory"], "at reservation only")
            self.assertEqual(result["manifest_sha256"],
                             "4a6a5e95cd25315aaa295fc82673c77869b0c00d445b4a8e44282fe4b09817e3")
            (target/"assignments.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                research.experiment(args)

    def test_signal_fields_are_reserved_before_any_results(self):
        for first in (1707100171,1717100197):
            for key in (first,first+11801*127):
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,f"scheduled identifier {key}"):
                    research.check_public({key})
