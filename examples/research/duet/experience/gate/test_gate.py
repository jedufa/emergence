"""Synthetic negative controls for the branch, exposure and birth accounting."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.gate import analyze as analysis
from examples.research.duet.experience.gate import build, reciprocal, run


def synthetic(case):
    """256 living agents remain. Birth and death balance in every window."""
    seed,h,t,cap,n=case
    result=[]
    for phase,part in run.SPEC:
        mild=phase=="source"
        start=2400*(part-1) if mild else 57600+3600*(part-1)
        duration=2400 if mild else 3600
        seats=cap if mild else 512
        m=sum((tick+seed)%1021==0 for tick in range(start,start+duration))
        low=255*duration
        # Aggregated arithmetic fixture. There are no synthetic individual events.
        fields=dict(seed=seed,arm=(h if part<=12 else t) if mild else 60,phase=phase,part=part,
                    start=start,early=h,late=t,limit=cap,neighborhood=n,sample=m,ticks=duration,
                    decisions=duration*256,active=256,zero_width=256,live=low,
                    births=duration,delivered=duration,died=duration,
                    free_before=(seats-255)*duration,free_after=(seats-256)*duration,
                    reserves=128*duration,older=64*duration,rest=low,ready=low,
                    edges=duration,directed=2*duration,mutual=duration,sites=duration,winners=duration,
                    dead_new_parent=duration,dead_parent=duration,new_parent=duration,
                    successors=duration,both=duration)
        result.append([str(fields.get(k,0)) for k in run.HEADER])
    return result


class Accounts(unittest.TestCase):
    case=(49,40,60,384,8)

    def test_denial_and_capacity(self):
        rows=synthetic(self.case)
        z=run.validate(self.case,rows)
        obs=analysis.origin(self.case,z)
        self.assertEqual(obs["new_parent"],57600)
        self.assertEqual(obs["denied"],0)
        self.assertEqual(obs["vacant"],128)
        self.assertEqual(len(list(analysis.local({self.case:z}))),8)

    def test_reject_ledger_corruption(self):
        for name,value,reason in (
                ("sample",0,"sampling"),("free_after",1,"vacancy"),("ready",1,"allocation"),
                ("sites",0,"allocation"),("reserves",0,"reserves"),("living_new",1,"parenthood"),
                ("dead_new_parent",0,"parenthood"),("under30",1,"parenthood"),
                ("alt_60_8_edges",9,"nonmonotone"),("arm",60,"schedule")):
            with self.subTest(field=name):
                rows=synthetic(self.case)
                rows[0][run.HEADER.index(name)]=str(value)
                with self.assertRaisesRegex(ValueError,reason):
                    run.validate(self.case,rows)

    def test_cannot_change_late_threshold_at_earlier_time(self):
        rows=synthetic(self.case)
        rows[12][run.HEADER.index("arm")]="40"
        with self.assertRaisesRegex(ValueError,"schedule"):
            run.validate(self.case,rows)

    def test_cost_free_and_common_future(self):
        for i,k,v in ((24,"arm","40"),(28,"arm","40"),(10,"billed","1")):
            rows=synthetic(self.case)
            rows[i][run.HEADER.index(k)]=v
            with self.assertRaises(ValueError):
                run.validate(self.case,rows)

    def test_altered_native_anchor_rejected(self):
        with self.assertRaisesRegex(ValueError,"missing serial"):
            build.patch("nothing to patch")
        for bad in ("gone","anchor anchor"):
            with self.assertRaisesRegex(ValueError,"anchor drift"):
                build.edit(bad,"anchor","new")

    def test_unchanged_source_anchors(self):
        cu=build.REPO/build.NATIVE/"full_evolution_v2.cu"
        blob=cu.read_text()
        modified=build.patch(blob)
        self.assertIn("while (gate.left > 0)",modified)
        self.assertEqual(blob,cu.read_text())

    def test_contrasts_do_not_pool_repeated_seeds(self):
        data={}
        for seed in analysis.SEEDS:
            for c in analysis.CELLS:
                h,_,limit,n=c
                data[(seed,)+c]=dict(alive=int(h==60),short=0,all_births=100-h,
                                     response=Fraction(n,16),denied=512-limit,edge_rate=n)
        results=list(analysis.factors(data))
        self.assertEqual(len(results),12)
        for r in results:
            self.assertEqual(r["wins"]+r["losses"]+r["ties"],40)
        self.assertEqual(results[0]["wins"],40)
        self.assertEqual(results[1]["ties"],40)
        self.assertEqual(results[2]["mean_difference"],1)
        self.assertEqual(results[-1]["mean_difference"],Fraction(1,2))
        self.assertEqual(results[2]["adjusted"],Fraction(24,2**40))

    def test_half_switch_sign_and_ties(self):
        data={(s,)+c:dict(alive=int(c[0]==60),response=int(c[1]==60),
                             births1=100-c[0],births2=100-c[1])
              for s in analysis.TIMING for c in analysis.TIMED}
        q={r["effect"]:r for r in analysis.sequence(data)}
        self.assertEqual(len(q),10)
        self.assertEqual(q["early_alive"]["wins"],64)
        self.assertEqual(q["late_alive"]["ties"],64)
        self.assertEqual(q["early_minus_late_response"]["losses"],64)
        self.assertEqual(q["easier_more_births2"]["mean_difference"],20)

    def test_rank_direction_and_missing_group(self):
        case=self.case
        row=analysis.origin(case,run.validate(case,synthetic(case)))
        row.update(arm="a",alive=1,response=.3,flag=1,final_turnover=.01)
        groups=list(analysis.setting({0:row,1:dict(row,alive=0,response=.2,flag=0,final_turnover=.02),
                                      2:dict(row,arm="b")}))
        self.assertEqual(groups[0]["rank_final_turnover"],1)
        self.assertEqual(groups[0]["rank_harvest"],Fraction(1,2))
        self.assertEqual(groups[0]["rank_response"],1)
        self.assertIsNone(groups[1]["rank_response"])

    def test_decomposition(self):
        x,y=dict(decisions=30,births=4),dict(decisions=17,births=3)
        volume,rate=reciprocal.split(x,y)
        self.assertEqual(volume+rate,1)
        self.assertLess(rate,0)
        self.assertEqual(reciprocal.split(y,x),(-volume,-rate))

    def test_future_interaction(self):
        # Only histories that experience no threshold change survive.
        obs={(s,h,t):int(h==t) for s in reciprocal.FRESH for h in ("40","60") for t in ("40","60")}
        results=list(reciprocal.compare(obs))
        self.assertEqual([r["mean_difference"] for r in results],[-1,1,-1,0,2])
        self.assertEqual(results[-1]["n+2"],96)


if __name__=="__main__":
    unittest.main()
