"""Local admission regressions, without GPU execution."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import launch
else:
    import launch


class Tests(unittest.TestCase):
    def test_existing_identifier_stops_first_round(self):
        with tempfile.TemporaryDirectory() as td:
            inventory = Path(td)/"reserved.json"
            # This novel field is scheduled in the first round and is already
            # reserved by the completed five-hour study.
            inventory.write_text(json.dumps({"identifiers": [1940000020]}))
            with patch.dict(os.environ, DUET_PRIVATE_RESERVATIONS=str(inventory)):
                with self.assertRaisesRegex(ValueError, "1940000020"):
                    launch.science.reserve_check()

    def test_compiled_design_binds_inventory_and_native_ticks(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"duet-overnight-test"
            (root/"control").mkdir(parents=True)
            launch.adapter.atomic_write_json(root/"control/design.json",launch.science.freeze())
            (root/"control/private-reservations.json").write_text('{"identifiers":[]}')
            plan=launch.compile_plan(root,12)
            launch.assert_tick_native_plan_payload_v1(plan)
            provider=launch.Provider(999999999,0)
            request=provider.translate_batch(plan,plan["physical_batches"][0]["batch_id"])
            self.assertEqual(request.total_ticks,72000)
            self.assertEqual(request.profile_id,launch.PROFILE)
            self.assertEqual(plan["artifacts"]["private_reservations"]["sha256"],
                             launch.adapter.file_hash(root/"control/private-reservations.json"))




class CatalogTests(unittest.TestCase):
    def test_published_schedules(self):
        from examples.research.duet.experience.memory import edge
        from examples.research.duet.experience.sparse import study
        a = launch.science.amend
        self.assertEqual(a.relevant(int(v) for row in edge.cases() for v in row[:2]), set(a.EDGE_KEYS))
        self.assertEqual(tuple(study.KEYS), a.SPARSE_KEYS)

    def test_private_before_write(self):
        import sys
        with patch.object(sys, "argv", ["launch.py", "--root", str(launch.HERE), "--prepare"]):
            with self.assertRaisesRegex(ValueError, "outside the checkout"):
                launch.main()

    def test_changed_inventory_after_prepare(self):
        import sys
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            root = folder / "test"
            inventory = folder / "reservations.json"
            a = launch.science.amend
            proposal = {"identifiers": [a.BANDS[0]]}
            proposal[a.KEY] = a.recipe(set(proposal["identifiers"]))
            inventory.write_bytes(a.encode(proposal))
            self.addCleanup(launch.science._set_assignment)
            with (patch.dict(os.environ, DUET_PRIVATE_RESERVATIONS=str(inventory)),
                  patch.object(a, "public", return_value=set()),
                  patch.object(sys, "argv", ["launch.py", "--root", str(root), "--prepare"])):
                launch.main()
                self.assertEqual(launch.science.read(root/"control/design.json")["schema"], 2)
                proposal["identifiers"].append(321)
                inventory.write_bytes(a.encode(proposal))
                sys.argv[-1] = "--execute"
                with self.assertRaisesRegex(ValueError, "inventory changed"):
                    launch.main()


if __name__ == "__main__":
    unittest.main()
