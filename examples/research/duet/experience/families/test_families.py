"""Ensure missing descent is not confused with absence of an effect."""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.families import run


class FamilyTest(unittest.TestCase):
    def fixture(self,period=390):
        rows=[(10,257,1,2,512,5,0),(20,258,8,9,511,5,0)]
        a,b=8,258
        for i in range(13):
            j=259+2*i
            for k in (0,1):
                rows.append((30+i*period+k,j+k,a,b,540+k,0,0))
            a,b=j,j+1
        rows.extend([(0,j,0,0,0,0,0) for j in (283,284)])
        return rows

    def inspect(self,rows):
        data=b"".join(run.ENTRY.pack(*x) for x in rows)
        return run.family(data,10,dict(births=16,later_births=12,alive4800=2,first_birth=10))

    def test_shared_paths_deduplicated(self):
        rows=self.fixture()
        x=self.inspect(rows)
        self.assertEqual((x["first_reach"],x["ancestor_reach"]),(0,2))
        self.assertEqual((x["roots"],x["common"],x["ancestor_child"]),(2,2,258))
        self.assertEqual(len(list(run.inputs(x))),10)

    def test_lifespan_death_and_duplicate_tail(self):
        bad=self.fixture(350)
        with self.assertRaisesRegex(ValueError,"lifespan"):
            self.inspect(bad)
        bad[-1]=bad[-2]
        with self.assertRaisesRegex(ValueError,"census"):
            self.inspect(bad)

    def test_holes_and_birth_reconciliation(self):
        for m,gap in enumerate((0,0,1,1,2,0,0)):
            if not m:
                continue
            case=(1,m,257,1,2,7,128)
            row=[*case,int(m<=4),gap,1,int(m in (3,4)),4800,100,344,12]
            run.validate(case,row)
            row[8]+=1
            with self.assertRaises(ValueError):
                run.validate(case,row)

    def test_deduplication(self):
        v=dict(seed=1,first_reach=2,ancestor_child=257,ancestor_a=1,ancestor_b=2,
               ancestor_step=2,ancestor_site=9)
        self.assertEqual([k[1] for k in run.inputs(v)],list(range(1,7)))


if __name__=="__main__":
    unittest.main()
