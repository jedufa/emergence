"""Local admission regressions, without GPU execution."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
