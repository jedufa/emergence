"""Small independent checks on the transfer protocol and an old-data round trip."""
import csv
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel, forecast, audit
from examples.research.duet.experience.headroom.from_birth.transfer import comparisons as stats
from examples.research.duet.experience.headroom.from_birth.forecast import test_forecast


class Transfer(unittest.TestCase):
    def test_driver_difference(self):
        old = panel.source("standard")
        self.assertEqual(old, (panel.run.HERE/"world.cpp").read_bytes())
        new = panel.source("cheap")
        self.assertEqual(old.replace(b"{128,false}", b"{256,false}").replace(b"&127u", b"&255u"), new)
        self.assertEqual(sha256(new).hexdigest(),
                         "c7bf21fc622d4a8d842e4bc60dbcc90256cfacbbb86fe57a8f9792506bc2eb39")
        for width in range(13):
            def charges(bits):
                return {n for n in range(256) if n % (1 << bits) < width}
            self.assertTrue(charges(8) <= charges(7))
            self.assertEqual((len(charges(8)), len(charges(7))), (width, 2*width))

    def test_assignment(self):
        self.assertEqual(panel.SEEDS, [3920000071 + 19763*i for i in range(256)])
        self.assertEqual(panel.ARMS["standard"], panel.SEEDS[::4])
        self.assertEqual(panel.ARMS["cheap"], panel.SEEDS)
        self.assertEqual(panel.CONTROLS, panel.SEEDS[::64])
        self.assertTrue(set(panel.SEEDS).isdisjoint(panel.previous.SEEDS))
        for price, seeds in panel.ARMS.items():
            groups = list(audit.groups(price))
            self.assertEqual(groups[-1], ("controls.csv", panel.cases(panel.CONTROLS)))
            self.assertEqual([k for _, group in groups[:-1] for k in group], panel.cases(seeds))

    def test_prediction_consumes_prefix_only(self):
        seed = panel.SEEDS[0]
        mild = test_forecast.prefix().replace(str(panel.previous.SEEDS[0]).encode(), str(seed).encode())
        src = BytesIO(mild + b"\xffDo not read\n")
        r = forecast.predict.prediction(seed, src)
        self.assertEqual(src.tell(), len(mild))
        self.assertEqual(r["development_sha256"], sha256(mild).hexdigest())
        self.assertEqual((r["predict"], r["depth_predict"]), (1, 1))

    def test_sign_exhaustive(self):
        for size in range(10):
            imbalances = [abs(sum(signs)) for signs in product((-1, 1), repeat=size)]
            for wins in range(size+1):
                losses = size-wins
                exceed = sum(x >= abs(wins-losses) for x in imbalances)
                self.assertEqual(stats.chance(wins, losses), Fraction(exceed, len(imbalances)))
        with self.assertRaises(ValueError):
            stats.chance(-1, 3)

    def test_strict_family_threshold(self):
        self.assertEqual(stats.FAMILY, 6)
        self.assertEqual(stats.decision(Fraction(1, 120), True)["passed"], 0)
        self.assertEqual(stats.decision(Fraction(1, 121), True)["passed"], 1)
        self.assertEqual(stats.decision(Fraction(1, 121), False)["passed"], 0)
        self.assertEqual(stats.decision(Fraction(1), True)["adjusted"], 1)

    def test_paired_scope(self):
        rows = [dict(price=price, seed=seed, predict=1, depth_predict=0, intact=int(price == "cheap"),
                     specific=0, depth=Fraction(int(price == "standard"), 4))
                for price, group in panel.ARMS.items() for seed in group]
        intact, specific, depth, survival = list(stats.paired(rows))
        self.assertEqual([x["passed"] for x in (intact, specific, depth, survival)], [1, 0, 0, 1])
        self.assertEqual((intact["wins"], specific["losses"]), (256, 256))
        self.assertEqual((depth["losses"], survival["wins"]), (64, 64))
        self.assertEqual(depth["mean_difference"], -Fraction(1, 4))
        with self.assertRaises(ValueError):
            list(stats.paired(rows[:-1]))

    def test_calibration(self):
        old = stats.historical_rates()
        rates = {k: Fraction(sum(v), len(v)) for k, v in old.items()}
        self.assertEqual(rates["response", "intact", 1], Fraction(14, 17))
        self.assertEqual(rates["response", "specific", 1], Fraction(12, 17))
        self.assertEqual(rates["depth", "intact", 1], Fraction(13, 15))
        self.assertEqual(rates["depth", "specific", 0], Fraction(1, 241))
        rows = [dict(price=price, predict=0, depth_predict=i % 2, intact=i % 2, specific=0)
                for price, group in panel.ARMS.items() for i, _ in enumerate(group)]
        cal = list(stats.calibration(rows, old))
        self.assertEqual((cal[1]["n"], cal[1]["observed"], cal[1]["gap"]), (0, "", ""))
        scores = list(stats.scores(cal))
        self.assertEqual(scores[0]["brier"], Fraction(1, 2))
        self.assertEqual(scores[0]["constant_rate"], Fraction(14, 256))
        self.assertEqual(scores[2]["brier"], (Fraction(2, 15)**2+Fraction(1, 241)**2)/2)
        tests = list(stats.enrichment(scores))
        self.assertEqual([t["p"] for t in tests], [1, 1])

    def test_old_cases_round_trip(self):
        # A tiny historical fixture tests mechanics only. No new outcomes are opened.
        first = panel.previous.SEEDS[0]
        old = panel.previous.HERE/"data"/"windows_0.csv"
        body = b"".join(old.read_bytes().splitlines(keepends=True)[:41])
        with tempfile.TemporaryDirectory() as work, patch.object(panel, "SEEDS", [first]), \
                patch.object(panel, "ARMS", {"cheap": [first], "standard": [first]}), \
                patch.object(panel, "CONTROLS", [first]):
            root = Path(work)
            raw, seal, out = root/"raw", root/"flags.csv", root/"data"
            for price, stage in product(panel.ARMS, ("main", "alternate")):
                d = raw/price/stage
                d.mkdir(parents=True)
                (d/panel.labels((first, "move"))).write_bytes(body)
            forecast.seal(raw, seal)
            audit.build(out, raw, seal)
            audit.verify(out, raw, seal, verbose=False)
            with (out/"paired.csv").open(newline="") as src:
                self.assertEqual([x["ties"] for x in csv.DictReader(src)][2:], ["1", "1"])
            target = raw/"cheap"/"alternate"/panel.labels((first, "move"))
            target.write_bytes(body+b"\n")
            with self.assertRaises(ValueError):
                audit.verify(out, raw, seal, verbose=False)
            seal.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                audit.verify(out, sealed=seal)


if __name__ == "__main__":
    unittest.main()
