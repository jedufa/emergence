"""Offline control, coverage, exact arithmetic and alternate-build checks."""
import contextlib
import csv
import io
from math import comb
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.delay.matched.signal import audit, run


def extinct(key):
    row = dict.fromkeys(run.a.HEADER, 0)
    row.update(zip(run.a.IDS, key, strict=True))
    row.update(ticks=1, decisions=256)
    row.update(dict.fromkeys(run.a.HASHES, "0"*64))
    return row


class Controls(unittest.TestCase):
    def test_silent_checks(self):
        source = extinct(next(run.assignments()))
        run.silent_check(source)
        for field in ("changed","both","late_changed","cut_altered","cut_paid","cut_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                run.silent_check({**source, field:1})
        run.silent_check(dict(source, timing=1, late_timing=1, flat_altered=1))

    def test_sources_and_unbound_cache(self):
        frozen = run.identity()
        for mode in run.study.MODES:
            normal = run.sources("intake", mode).splitlines()
            silent = run.sources("silent", mode).splitlines()
            self.assertEqual(len(normal), 31)
            changed, = [a for a,b in zip(normal,silent,strict=True) if a!=b]
            self.assertTrue(changed.endswith(b"/growth/field.hpp"))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            folder = root/"work-silent-main"
            folder.mkdir()
            with self.assertRaisesRegex(ValueError, "unbound output"):
                run.bind(root, frozen)
            run.native.save(root/"identity.json", run.encoded(frozen))
            for content in (None, frozen["sources"]["intake-main"]):
                if content:
                    (folder/"source.sha256").write_text(content+"\n")
                with self.assertRaisesRegex(ValueError, "unbound build"):
                    run.bind(root, frozen)

    def test_synthetic_runner_and_offline_audit(self):
        # Replace compilation and every execution. Exercise the receipt paths
        # with artificial one-tick losses, never a simulation.
        refs = {run.study.key(r):r for r in run.controls()["intake"]}

        def fake(exe, key, folder):
            return refs[key] if key in refs else extinct(key)

        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(run,"build",return_value=None), patch.object(run.native,"execute",fake):
            root = Path(work)
            run.run(root,2)
            self.assertEqual(len(list(root.glob("work-*/*/*.csv"))), 520)
            result = audit.verify(root,record=True)
            self.assertEqual(result["primary"]["neither"],128)
            self.assertEqual(result["arms"]["silent"]["early_losses"],128)
            with patch.object(run.native,"execute",side_effect=AssertionError("unexpected execution")):
                run.run(root,2)
            self.assertEqual(audit.verify(root), result)
            for name in ("silent-alt.csv", "intake-main.csv", "controls-intake-main.csv",
                         "identity.json", "pairs.csv", "summary.json"):
                path = root/name
                data = path.read_bytes()
                path.write_bytes(data[:-2])
                with self.subTest(name=name), self.assertRaises(ValueError):
                    audit.verify(root)
                path.write_bytes(data)
            path = root/"silent-alt.csv"
            path.write_bytes(path.read_bytes().replace(b"0"*64,b"1"*64,1))
            with self.assertRaisesRegex(ValueError,"alternate disagreement"):
                audit.verify(root)
            receipt = next(root.glob("work-silent-main/*/*.csv"))
            receipt.write_bytes(receipt.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "receipt drift"):
                run.run(root,1)


class Arithmetic(unittest.TestCase):
    def test_direction_ties_and_missing(self):
        for wins,losses,expected in ((0,0,False),(5,0,False),(6,0,True),(0,6,False),(10,2,True)):
            result = audit.primary(wins,losses,0,128-wins-losses)
            d = wins+losses
            frequency = sum(abs(2*i.bit_count()-d)>=abs(wins-losses) for i in range(1<<d))
            self.assertEqual(result["p"], frequency/2**d)
            self.assertIs(result["passed"], expected)
        with self.assertRaises(ValueError):
            audit.primary(0,0,0,127)

    def test_exact_interval_inversion(self):
        # Independently test the complementary binomial tail on the endpoints.
        for x in (1,9,64,127,128):
            lo = audit.lower(x)
            for shift,sign in ((0,1),(1,-1)):
                p = (lo+shift)/audit.SCALE
                probability = sum(comb(128,k)*p**k*(1-p)**(128-k) for k in range(x))
                self.assertGreaterEqual(sign*(probability-.9875),-2e-14)
        for w,l in ((0,0),(6,0),(11,3),(128,0)):
            low,high = audit.primary(w,l,0,128-w-l)["conservative_95_pp"]
            inverse = audit.primary(l,w,0,128-w-l)["conservative_95_pp"]
            self.assertEqual(inverse,[-high,-low])
            self.assertLessEqual(low, 100*(w-l)/128)
            self.assertGreaterEqual(high, 100*(w-l)/128)


class Publication(unittest.TestCase):
    def test_all_pairs_independently(self):
        result = audit.verify()
        outcomes = {}
        for condition in ("intake","silent"):
            main,alt = (audit.DATA/f"{condition}-{m}.csv" for m in ("main","alt"))
            self.assertEqual(main.read_bytes(),alt.read_bytes())
            with main.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),128)
            flags = []
            for i,row in enumerate(rows):
                self.assertEqual((int(row["idx"]),int(row["seed"]),int(row["field"])),
                                 (i,1707100171+11801*i,1717100197+11801*i))
                self.assertEqual((row["period"],row["sensor"],row["arm"]),("3","intake","delay"))
                flags.append(int(row["normal_active"])>0)
            outcomes[condition] = flags
        signs = [i-s for i,s in zip(outcomes["intake"],outcomes["silent"],strict=True)]
        test = result["primary"]
        self.assertEqual((test["intake_only"],test["silent_only"]),(signs.count(1),signs.count(-1)))
        self.assertEqual(test["difference_pp"],100*sum(signs)/128)
        distribution = [1]
        for v in signs:
            if v:
                distribution = [a+b for a,b in zip([0]+distribution,distribution+[0])]
        extreme = sum(v for i,v in enumerate(distribution) if abs(2*i+1-len(distribution))>=abs(sum(signs)))
        self.assertEqual(test["p"], extreme/sum(distribution))
        self.assertEqual(test["passed"], sum(signs)>0 and 20*extreme<sum(distribution))


if __name__=="__main__":
    unittest.main()
