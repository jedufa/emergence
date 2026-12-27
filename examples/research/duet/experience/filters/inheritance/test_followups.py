"""Check the later selected birth, the timing controls and the independent follow-up."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest

from examples.research.duet.experience.filters.inheritance import (
    later, records, resilience, streams, timing)

HERE=Path(__file__).resolve().parent


class FollowupTests(unittest.TestCase):
    def test_sites_and_families(self):
        witness=json.loads((HERE/"alternative/receipt.json").read_text())
        x=witness["selected"]
        self.assertEqual((x["child"],x["side"],x["index"],x["old"],x["new"]),(171944,1,45,0,1))
        self.assertEqual(x["entry"],[171355,0])
        self.assertEqual(x["added"],"3=C-B")
        self.assertEqual(x["actual"][3]["taps"],[0,-1,1])
        self.assertEqual(x["restored"][3]["taps"],[0,-2,1])
        last=records.read(HERE/"alternative/timeline.csv")[-1]
        self.assertEqual(int(last["first_family"]),int(last["live"]))
        self.assertEqual(int(last["first_copy0"])+int(last["first_copy1"]),0)
        self.assertEqual(int(last["physical"]),2*int(last["live"]))

    def test_later_control_field_is_separate(self):
        witness=json.loads((HERE/"alternative/receipt.json").read_text())
        prefix,=records.read(HERE/"later/prefix.csv")
        rows=records.read(HERE/"later/episodes.csv")
        with redirect_stdout(io.StringIO()):
            comparisons=list(later.audit(prefix,rows,witness))
            self.assertEqual([(t["wins"],t["losses"],t["passed"]) for t in comparisons],
                             [(0,0,0),(1,0,0),(1,0,0)])
            self.assertTrue(all(t["adjusted"]==1 for t in comparisons))
            self.assertGreater(int(rows[0]["active"]),0)
            rows[0]["sha256"]="0"*64
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                list(later.audit(prefix,rows,witness))

    def test_missed_and_selected_kept_separate(self):
        raw=records.read(HERE/"resilience/episodes.csv")
        outcomes=[dict(seed=int(x["seed"]),field=int(x["field"]),arm=x["arm"],
                       live=int(x["live"])) for x in raw]
        self.assertEqual(len(outcomes),240)
        by_origin=list(resilience.summarize(outcomes))
        flagged=[x for x in by_origin if x["group"]=="flag"]
        missed,=[x for x in by_origin if x["group"]=="miss"]
        self.assertEqual(len(flagged),11)
        self.assertEqual(missed["seed"],3951426080)
        self.assertEqual(sum(x["intact"] for x in flagged),9)
        self.assertEqual(sum(x["frozen_wins"] for x in flagged),1)
        self.assertEqual(sum(x["frozen_losses"] for x in flagged),1)
        self.assertTrue(all(x["frozen"] and not x["frozen_third"] for x in by_origin))
        self.assertTrue(all(x["frozen_new"]==4 for x in by_origin if x["intact"]))

    def test_repeated_fork_and_date_checks(self):
        rows=records.read(HERE/"timing/episodes.csv")
        self.assertEqual(len(rows),730)
        summary=list(timing.audit(rows))
        self.assertEqual([x["intact"] for x in summary],[0,14,23,24,24,1,12,10,24,24])
        self.assertEqual([x["frozen"] for x in summary],[0,24,24,24,24,2,24,22,24,24])
        self.assertTrue(all(x["third"]==0 for x in summary))
        for index,name,value in ((0,"sha256","1"*64),(1,"before","0"*64),(1,"initial","511"),
                                 (1,"tick","58501"),(2,"point_changes","1")):
            altered=rows.copy()
            altered[index]=dict(rows[index],**{name:value})
            with self.subTest(field=name),self.assertRaises((ValueError,RuntimeError,AssertionError)):
                list(timing.audit(altered))

    def test_point_masks_and_changed_targets(self):
        rows=[x for i in range(4) for x in records.read(HERE/"streams"/f"episodes_{i}.csv")]
        winners=[x for x in rows if x["arm"]=="varied" and int(x["live"])]
        self.assertEqual([(int(x["field"]),int(x["draw1"])) for x in winners],[(3940316921,0)])
        self.assertEqual(sum(int(x["draw1"])==1 for x in rows if x["arm"]=="varied"),5)
        with redirect_stdout(io.StringIO()):
            stats=streams.audit(rows)
            self.assertEqual([(t["wins"],t["losses"]) for t in stats],[(21,1),(35,1),(1,0)])
            for index,name,value in ((1,"mask","0"),(2,"checked","0"),(0,"draw1","0")):
                altered=rows.copy()
                altered[index]=dict(rows[index],**{name:value})
                with self.subTest(field=name),self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    streams.audit(altered)


if __name__=="__main__":
    unittest.main()
