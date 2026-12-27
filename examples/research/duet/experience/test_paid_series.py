"""Small synthetic histories for the paid, timing and fertility analyses."""
import csv
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from examples.research.duet.experience.carry_fresh import analyze as fresh, run as shared
from examples.research.duet.experience.cycles import analyze as cycles
from examples.research.duet.experience.fertility import analyze as fertility
from examples.research.duet.experience.joint import analyze as joint
from examples.research.duet.experience.native_return import run as native
from examples.research.duet.experience.opportunity import run as opportunity
from examples.research.duet.experience.return_path import replay
from examples.research.duet.experience.upkeep import analyze as upkeep


def row(header, **fields):
    if fields.keys() - set(header):
        raise KeyError(fields.keys() - set(header))
    return [str(fields.get(k, 0)) for k in header]


def set_counts(record, header, **values):
    for k, value in values.items():
        record[header.index(k)] = str(value)


def windows(seed, arm, spec=None):
    """Keep 256 living agents. Each challenge starts at the same source."""
    data = []
    for phase, part in spec or upkeep.schedule(arm):
        ticks = 2400 if phase == "source" else 3600
        start = (0 if phase == "source" else 57600) + (part-1)*ticks
        data.append(row(upkeep.HEADER, seed=seed, arm=arm, phase=phase, part=part,
                        ticks=ticks, start=start, decisions=256*ticks, active=256,
                        births=ticks, breeders=200, first_unit=1, first_deep=10,
                        wide=1, deep=1, zero_width=255, largest=3, oldest=3,
                        power=3, copied=3, exposure=3*ticks, squared=9*ticks))
    return data


class CSVTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def table(self, name, header, data):
        path = self.root/name
        with path.open("w", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(data)
        return path


class CombinedPanel(CSVTest):
    def test_orders_and_exact_directions(self):
        self.assertEqual(len(set(joint.CASES)), 160)
        self.assertTrue(set(joint.SEEDS).isdisjoint(fertility.SEEDS + fertility.FRESH))
        values = {(s, arm): dict(success=int(arm in ("S40", "S60") or (arm == "P60" and s == joint.SEEDS[0])))
                  for s, arm in joint.CASES}
        results = list(joint.effects(values))
        self.assertEqual([(r["first"], r["second"], r["wins"], r["losses"], r["ties"]) for r in results],
                         [("S60","P60",39,0,1), ("S60","S40",0,0,40), ("S60","P40",40,0,0),
                          ("S40","P40",40,0,0), ("P60","P40",1,0,39)])
        self.assertEqual(results[2]["adjusted"], Fraction(10, 2**40))
        self.assertEqual(results[-1]["adjusted"], 1)

    def test_native_build_comparison_is_sensitive_to_any_window(self):
        header = ["condition", *upkeep.HEADER]
        blocks = [[[arm, *r] for r in windows(seed, joint.label(arm), joint.SPEC)]
                  for seed, arm in joint.CASES[:4]]
        ref = self.table("ref", header, sum(blocks, []))
        fwd = self.table("forward", header, blocks[0])
        rev = self.table("reverse", header, sum(blocks[:0:-1], []))
        with patch.object(joint, "CASES", joint.CASES[:4]):
            joint.check_direct(ref, fwd, rev)
            with self.assertRaisesRegex(ValueError, "differs"):
                joint.check_direct(ref, fwd, fwd)
            rev.write_bytes(rev.read_bytes().replace(b"256", b"255", 1))
            with self.assertRaisesRegex(ValueError, "differs"):
                joint.check_direct(ref, fwd, rev)
            rev.write_bytes(b"".join(rev.read_bytes().splitlines(keepends=True)[:-1]))
            with self.assertRaisesRegex(ValueError, "partial history"):
                joint.check_direct(ref, fwd, rev)


class FreshCosts(CSVTest):
    def test_matched_new_origins(self):
        seeds = [3880000037 + 10889*i for i in range(64)]
        self.assertTrue(set(seeds).isdisjoint(upkeep.KEYS))
        self.assertEqual(list(shared.cases()), [(s, a) for s in seeds for a in ("pool128", "own128")])

    def test_only_source_may_bill_an_empty_controller(self):
        key = (42, "pool128")
        rows = windows(*key, shared.SPEC)
        charge = dict(billed=1, paid=1, empty_payers=1)
        set_counts(rows[0], upkeep.HEADER, **charge)
        shared.validate(key, rows)
        for phase in ("short", "third", "hard"):
            with self.subTest(phase=phase):
                trial = [r.copy() for r in rows]
                set_counts(trial[shared.SPEC.index((phase, 1))], upkeep.HEADER, **charge)
                with self.assertRaisesRegex(ValueError, "payment not personal"):
                    shared.validate(key, trial)

    def test_late_extinction_does_not_change_first_endpoint(self):
        key = (42, "own128")
        rows = windows(*key, shared.SPEC)
        for i, (phase, part) in enumerate(shared.SPEC):
            if phase == "hard" and part <= 5:
                set_counts(rows[i], upkeep.HEADER, billed=1, paid=1, payer_width=3)
            if phase == "hard" and part >= 5:
                if part == 5:
                    set_counts(rows[i], upkeep.HEADER, active=0, wide=0, deep=0,
                               zero_width=0, largest=0, oldest=0, power=0, copied=0)
                else:
                    rows[i] = row(upkeep.HEADER, seed=42, arm="own128", phase="hard",
                                  part=part, start=75600, first_unit=1, first_deep=10)
        path = self.table("cost.csv", upkeep.HEADER, rows)
        with patch.object(fresh, "cases", return_value=[key]):
            rec = fresh.read(path)[key]
        self.assertEqual((rec["alive"], rec["late_alive"], rec["hard_ticks"]), (1, 0, 14400))
        self.assertEqual(rec["hard_fee"], 5)

    def test_exact_tests_distinguish_joint_width_and_shared_controls(self):
        rows = {}
        for i, seed in enumerate(fresh.SEEDS):
            rows[seed, "pool128"] = dict(present=i != 63, alive=i < 10, late_alive=i < 4,
                                         short=False, third=i < 2, width=2, response=int(i < 10))
            rows[seed, "own128"] = dict(present=True, alive=False, late_alive=False,
                                        short=True, third=True, width=1, response=0)
        tests = {t["effect"]: t for t in fresh.effects(rows)}
        self.assertEqual({name: t["wins"] for name, t in tests.items()},
                         dict(alive=10, late_alive=4, width=63, response=10, short=10, third=8))
        self.assertEqual(tests["width"]["ties"], 0)
        self.assertEqual(tests["response"]["ties"], 54)
        self.assertEqual(tests["alive"]["adjusted"], 6 * 2 / 2**10)
        self.assertEqual(tests["third"]["adjusted"], 6 * 2 / 2**8)

    def test_delayed_cost_reuses_only_the_free_prefix(self):
        rows = windows(42, "free") + windows(42, "delayed")[24:]
        set_counts(rows[-1], upkeep.HEADER, billed=1, paid=1, payer_width=3)
        paths = opportunity.validate(42, "free", rows)
        for i in range(1, 25):
            self.assertEqual(paths["free"]["source", i], paths["delayed"]["source", i])
        self.assertEqual([paths[a]["hard", 4]["paid"] for a in ("free", "delayed")], [0, 1])
        rows[-1][1] = "free"
        with self.assertRaisesRegex(ValueError, "identity"):
            opportunity.validate(42, "free", rows)


class Fertility(CSVTest):
    def test_quarter_flag_pools_counts_and_preserves_missing_probes(self):
        rows = []
        for seed, n in enumerate((4, 5, 0)):
            part = windows(seed, "65")
            if n:
                set_counts(part[21], upkeep.HEADER, audited=1, checks=1, probes=1, different=1, favors=1)
                set_counts(part[23], upkeep.HEADER, audited=n-1, checks=n-1, probes=n-1, same=n-1)
            rows.extend(part)
        path = self.table("pressure.csv", upkeep.HEADER, rows)
        scores = fertility.records(path, ("65",), range(3))
        self.assertEqual([(v["response"], v["flag"]) for v in scores.values()],
                         [(Fraction(1, 4), 1), (Fraction(1, 5), 0), (0, 0)])

    def test_unreachable_threshold_rejects_even_one_birth(self):
        rows = [row(upkeep.HEADER, seed=42, arm="90", phase=p, part=j, start=385)
                for p, j in upkeep.schedule("90")]
        set_counts(rows[0], upkeep.HEADER, start=0, ticks=385, decisions=60000)
        path = self.table("high.csv", upkeep.HEADER, rows)
        score = fertility.records(path, ("90",), [42])[42, "90"]
        self.assertEqual((score["died"], score["reached"], score["alive"]), (256, 0, 0))
        set_counts(rows[0], upkeep.HEADER, births=1)
        self.table("high.csv", upkeep.HEADER, rows)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            fertility.records(path, ("90",), [42])

    def test_replication_uses_new_pairs_and_three_adjusted_tests(self):
        self.assertEqual(len(set(fertility.FRESH)), 96)
        self.assertTrue(set(fertility.FRESH).isdisjoint(fertility.SEEDS))
        seeds = fertility.FRESH[:8]
        rows = []
        for seed in seeds:
            low = windows(seed, "40")
            set_counts(low[0], upkeep.HEADER, births=2401)
            rows.extend(low + windows(seed, "60"))
        self.table("panel.csv", upkeep.HEADER, rows)
        with patch.object(fertility, "FRESH", seeds):
            fertility.fresh(self.root, self.root/"out")
        with (self.root/"out"/"effects.csv").open(newline="") as src:
            counts = {r["test"]: r for r in csv.DictReader(src)}
        self.assertEqual(set(counts), {"all_births", "response", "alive"})
        self.assertEqual(int(counts["all_births"]["wins"]), 8)
        self.assertEqual(float(counts["all_births"]["adjusted"]), 3 * 2 / 2**8)
        self.assertEqual(int(counts["alive"]["ties"]), 8)

    def test_birth_direction_and_separate_test_families(self):
        rows = {(s, arm): dict(all_births=90-int(arm), response=Fraction(int(arm), 100),
                               alive=arm != "90", short=0)
                for s in fertility.SEEDS for arm in fertility.ARMS + fertility.EXTRA}
        for extra, count, high, low in ((False, 12, "60", "40"), (True, 8, "65", "60")):
            tests = {(r["test"], r["first"], r["second"]): r for r in fertility.effects(rows, extra)}
            self.assertEqual(len(tests), count)
            self.assertEqual(tests["all_births", low, high]["wins"], 32)
            self.assertEqual(tests["response", high, low]["adjusted"], count * 2 / 2**32)
            self.assertEqual(tests["alive", high, low]["ties"], 32)

    def test_fisher_transfer_and_absent_flag_group(self):
        rows = {}
        for i, s in enumerate(fertility.SEEDS):
            rows[s, "65"] = dict(flag=i < 4, alive=i < 4)
            rows[s, "66"] = dict(flag=False, alive=i == 0)
        first, second = fertility.forecasts(rows)
        self.assertEqual(first["difference"], 1)
        self.assertEqual(first["adjusted"], 2 / comb(32, 4))
        self.assertEqual(second["adjusted"], 1)
        self.assertIsNone(second["flag_rate"])
        self.assertIsNone(second["difference"])
        self.assertEqual(second["other_rate"], Fraction(1, 32))


class NativeReturn(CSVTest):
    def setUp(self):
        super().setUp()
        self.key = (3332869354, "121", 128)
        self.rows, self.copies = [], []
        tick = 0
        for period, lag in enumerate(self.key[1], 1):
            for phase, count, duration in (("source", 24, 2400), ("hard", 4, 3600)):
                for part in range(1, count+1):
                    end = tick + duration
                    self.rows.append(row(native.HEADER, period=period, lag=lag, seed=self.key[0],
                                         constant=0, phase=phase, part=part, start=tick, ticks=duration,
                                         active=256, decisions=256*duration, births=duration, born=end,
                                         empty_births=end, empty_now=256, first_birth=1,
                                         first_descendant=50, generations=end//300))
                    tick = end
            if period > 1:
                for mode in ("short", "target"):
                    self.copies.append(row(native.FORK, period=period, mode=mode, ticks=14400,
                                           decisions=14400*256, births=14400, active=256))

    def test_archive_matches_only_intact_rows_at_the_same_gain(self):
        history = [r[4:] for r in self.rows[:28]]
        other = history[0].copy()
        other[1] = "1"
        short = history[-1].copy()
        short[2] = "short"
        path = self.table("previous.csv", native.HEADER[4:], [other, *history[:24], short, *history[24:]])
        native.validate(self.key, self.rows, self.copies, path)
        history[-1][-1] = "1"
        self.table("previous.csv", native.HEADER[4:], history)
        with self.assertRaisesRegex(ValueError, "past run differs"):
            native.validate(self.key, self.rows, self.copies, path)

    def test_first_period_never_charged_and_second_lag_counts_depth_three(self):
        set_counts(self.rows[27], native.HEADER, paid=1)
        with self.assertRaisesRegex(ValueError, "trajectory integrity"):
            native.validate(self.key, self.rows, self.copies)
        set_counts(self.rows[27], native.HEADER, paid=0)
        set_counts(self.rows[28], native.HEADER, deep=1, third=0)
        with self.assertRaisesRegex(ValueError, "trajectory integrity"):
            native.validate(self.key, self.rows, self.copies)

    def test_control_identity_and_duration(self):
        with self.assertRaisesRegex(ValueError, "copy identity"):
            native.validate(self.key, self.rows, self.copies[::-1])
        set_counts(self.copies[-1], native.FORK, ticks=14399)
        with self.assertRaisesRegex(ValueError, "copy integrity"):
            native.validate(self.key, self.rows, self.copies)


class Timing(CSVTest):
    def test_cycle_contrasts_and_strict_boundary(self):
        self.assertEqual(cycles.differences((1, 3, 7), (5, 2, 6)), (4, 1, -1, 5, 0))
        for route in ("121", "212"):
            key = (42, route)
            data = {(*key, i): {"live": Fraction(1 if lag == "2" else -1, 9)}
                    for i, lag in enumerate(route, 1)}
            self.assertEqual(cycles.strict(data, key, "live"), 1)
            data[(*key, 2)]["live"] *= Fraction(9, 10)
            self.assertEqual(cycles.strict(data, key, "live"), 0)

    def test_cycle_endpoints_pool_probes_and_keep_extinct_periods(self):
        live, garden = [], []
        for period in (1, 2, 3):
            n = 256 if period == 1 else 0
            for part in range(1, 25):
                ticks = 2400 if n else int(period == 2 and part == 1)
                start = 2400*(part-1) if n else 57601-ticks
                live.append(row(cycles.run.HEADER, seed=42, route="121", period=period, part=part,
                                start=start, active=n, ticks=ticks, decisions=256*ticks))
            for policy in ("own", "fixed"):
                garden.append(row(cycles.run.GARDEN, seed=42, label=f"121_{period}", policy=policy,
                                  active=n, cases=48*n, pn=48*n, nn=48*n))
        set_counts(live[21], cycles.run.HEADER, eligible=1, older=1)
        set_counts(live[22], cycles.run.HEADER, eligible=3, newer=2)
        set_counts(live[23], cycles.run.HEADER, eligible=4, older=2, both=2)
        panel = self.table("live.csv", cycles.run.HEADER, live)
        fixed = self.table("garden.csv", cycles.run.GARDEN, garden)
        first, second, third = cycles.records(panel, fixed, [(42, "121")]).values()
        self.assertEqual(first["live"], Fraction(1, 8))
        # A positive opposite-order score can come entirely from avoiding recent gains.
        self.assertEqual((first["own"], first["early_effect"], first["recent_effect"]), (1, 0, -1))
        for r in (second, third):
            self.assertEqual((r["tick"], r["live"], r["own"]), (57601, 0, 0))
        set_counts(live[20], cycles.run.HEADER, eligible=1)
        self.table("live.csv", cycles.run.HEADER, live)
        with self.assertRaisesRegex(ValueError, "probe count"):
            cycles.records(panel, fixed, [(42, "121")])

    def test_return_calendar_controls_and_long_prefix(self):
        schedules = {mode: list(replay.timing(mode)) for mode in replay.MODES}
        primary = schedules["ABA"]
        self.assertEqual(primary, schedules["fork"])
        self.assertEqual(primary[:80], schedules["long"][:80])
        self.assertEqual(primary[80][2:], (205200, "hard", 1, 384))
        self.assertEqual(schedules["long"][80][2:], (204000, "source", 25, 144))
        self.assertEqual(schedules["long"][-1][2], 331200)
        self.assertEqual({r[1] for r in schedules["AAA"]}, {"A"})
        self.assertEqual({r[-1] for r in schedules["fixed"][24:]}, {384})

    def test_sustained_requires_two_living_endpoints_in_every_period(self):
        data = [dict(period=p, active=1, own=sign*value)
                for p, sign in enumerate((1, -1, 1), 1) for value in (0, .11, .13)]
        self.assertTrue(replay.sustained(data))
        self.assertFalse(replay.sustained(data[:-3]))
        self.assertFalse(replay.sustained(data[:-3] + data[-1:]))
        data[-2]["own"] = .10
        self.assertFalse(replay.sustained(data))
        data[-2].update(active=0, own=None)
        self.assertFalse(replay.sustained(data))

    def test_return_assay_missing_counts_and_signed_marginals(self):
        empty = [42, 0, "own", 0, 0, 0, 0, 0, 0]
        self.assertIsNone(replay.preference(empty))
        self.assertEqual(replay.marginals(empty), (None, None))
        earlier = [42, 0, "own", 1, 48, 48, 48, 0, 0]
        self.assertEqual(replay.preference(earlier), 1)
        self.assertEqual(replay.marginals(earlier), (1, 0))
        earlier[-1] = 49
        with self.assertRaisesRegex(ValueError, "assay counts"):
            replay.preference(earlier)


if __name__ == "__main__":
    unittest.main()
