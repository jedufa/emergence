"""Selection, matching and negative controls for the conditional field repeats."""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import fields as f


class ConditionalFieldTest(unittest.TestCase):
    def test_exact_fractions_cutoff_and_ties(self):
        def row(s,c,a):
            return dict(seed=s,carriers=c,alive57600=a,pattern_flag=int(a>0 and 3*c>=a))
        low=[row(i,1,6) for i in reversed(range(1,21))]
        rows=[row(22,0,0),row(23,170,510),row(24,170,509),row(25,170,511),*low]
        selected=f.select(rows)
        self.assertEqual([x["seed"] for x in selected],[24,23,25,*range(1,14)])
        self.assertEqual([x["pattern_flag"] for x in selected[:3]],[1,1,0])
        rows[1]["pattern_flag"]=0
        with self.assertRaises(ValueError):
            f.select(rows)

    def test_pairing_includes_neither_and_reverse(self):
        observations=[dict(intact=x,third=y) for x,y in [(0,0),(0,1),(1,0),(1,1),(1,0)]]
        self.assertEqual(f.paired(observations),
            dict(pairs=5,intact=3,third=2,only_intact=2,only_third=1,both=1,neither=1))

    def test_unchanged_scores_cannot_diverge(self):
        table={(p,i):dict(altered=0,active=20,ticks=3600,decisions=72000,births=15,
                          checks=10*int(p=="hard")) for p in f.PHASES for i in range(1,5)}
        self.assertEqual(f.compare(table)["first_different"],0)
        table["third",4]["active"]=0
        with self.assertRaises(ValueError):
            f.compare(table)
        table["third",4]["altered"]=2
        self.assertEqual(f.compare(table)["first_different"],4)

    def test_digest_and_field_identity(self):
        case=dict(seed=42)
        base=[["opening","reading"]]*36
        control=[["42","snapshot",*r] for r in base]
        wrong=[["42","snapshot","changed","reading"],*control[1:]]
        with self.assertRaisesRegex(ValueError,"replay"):
            list(f.histories(iter(wrong),case,base,"snapshot"))
        bad=[*control,*([["31","snapshot","opening","reading"]]*8)]
        with self.assertRaisesRegex(ValueError,"wrong field"):
            list(f.histories(iter(bad),case,base,"snapshot"))

    def test_schedule(self):
        self.assertEqual(f.FIELDS,tuple(4060000011+10193*i for i in range(8)))
        self.assertFalse(set(f.FIELDS)&set(f.forecast.SEEDS))
        self.assertEqual(len(f.EXTRA),64)
        self.assertEqual(len(set(f.EXTRA)),64)


if __name__=="__main__":
    unittest.main()
