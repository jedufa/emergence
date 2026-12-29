"""Synthetic whole-block audits. No native driver, campaign or expansion outcomes."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from . import paired as p


def row(seed, arm, ticks=700, active=0):
    alive = sha256(b"fixture").hexdigest()
    empty = sha256(b"").hexdigest()
    x = dict.fromkeys(p.COUNTS, 0)
    x.update(dict.fromkeys(p.FRAMES, alive))
    x.update(seed=seed, arm=arm, field=seed+100, ticks=ticks, decisions=ticks+255, rest=ticks+255,
             max_active=256, active=active, at2400=int(ticks > 2400), at4800=int(ticks > 4800),
             entry_active=int(ticks > 57600), challenge_ticks=max(ticks-57600, 0),
             births=(ticks-1)//512, challenge_births=max(ticks-57601, 0)//512,
             sampled=(min(ticks, 57600)+11)//19,
             entry_prior_sha256=alive if ticks > 57600 else empty,
             normal_prior_sha256=alive if active else empty,
             state1_sha256=alive if ticks > 4800 else "", state3_sha256=alive if ticks > 57600 else "")
    return x


class PairedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = Path(tmp.name)
        self.table = self.files / "assignments.csv"
        self.results = self.files / "worlds.csv"
        self.plan()
        self.seeds = range(1, 7)
        self.rows = [row(s, a) for s in self.seeds for a in p.ARMS]

    def plan(self, **overrides):
        spec = dict(name="fixture", backend="cpu", founders=6, first=1, field_first=101,
                    stride=1, arms=list(p.ARMS), contrasts=[list(reversed(p.ARMS))])
        for name, blob in p.assist.artifacts({**spec, **overrides}).items():
            (self.files / name).write_bytes(blob)

    def read(self, rows):
        with self.results.open("w", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return p.review(self.table, self.results)

    def test_blind_even_when_no_disagreement(self):
        _, before = p.allocation(self.table)
        expected = sorted(self.seeds, key=lambda s: sha256(f"duet-audit-1/{s}".encode()).digest())
        self.assertEqual(before["blind_order"], expected)
        report = self.read(self.rows)
        self.assertEqual(report, json.loads(json.dumps(report)))
        self.assertEqual(report["contrasts"]["active"]["ties"], 6)
        self.assertEqual(report["arms"][p.MOVING]["events"]["lag3"]["ineligible"], 6)
        self.assertEqual([x["seed"] for x in report["followup"]], expected[:1])
        self.assertEqual(report["followup"][0]["reasons"], ["blind audit"])
        self.assertEqual(report["blind_order"], before["blind_order"])

    def test_arms_and_input_order(self):
        for winner in p.ARMS:
            rows = [row(x["seed"], winner, 72000, 1) if x["arm"] == winner else x for x in self.rows]
            for arms in (p.ARMS, p.ARMS[::-1]):
                self.plan(arms=list(arms), contrasts=[list(arms)])
                report = self.read(rows[::-1])
                self.assertEqual(report["acquisition_order"], list(self.seeds))
                c = report["contrasts"]["active"]
                sign = 1 if winner == p.MOVING else -1
                self.assertEqual(c["difference_pp"], 100*sign)
                k = "misses" if sign == 1 else "false_alarms"
                self.assertEqual(c["static_predicts_moving"][k], list(self.seeds))
                self.assertEqual(report["followup"], self.read(rows)["followup"])

    def test_entry_losses_and_exact_boundaries(self):
        for i, t in enumerate((2400, 4800, 57600, 57601, 72000)):
            self.rows[2*i+1] = row(i+1, p.MOVING, t)
        report = self.read(self.rows)
        self.assertEqual([report["contrasts"][k]["wins"] for k in p.STAGES], [4, 3, 2, 0])
        self.assertEqual(report["arms"][p.MOVING]["entry"], 2)

    def test_decision_and_phase_limits(self):
        x = row(1, p.STATIC, 57601)
        # A single challenge tick isolates its bound from the whole-life limit.
        limits = dict(paid=x["decisions"], births=x["decisions"]//2,
                      challenge_births=256, lag7_changes=x["sampled"])
        x.update(limits, max_active=512, entry_active=512)
        self.read([x, *self.rows[1:]])
        for key, limit in limits.items():
            message = "private effects" if key == "lag7_changes" else "population or phase"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                self.read([{**x, key: limit+1}, *self.rows[1:]])

    def test_population_turnover_and_lifespan(self):
        x = row(1, p.STATIC, 72000, 1)
        p.physical(x)
        development = x['births']-x['challenge_births']
        for change in (dict(challenge_births=0), dict(entry_active=development+1),
                       dict(at2400=development+1), dict(at4800=development+1),
                       dict(decisions=72000+254, rest=72000+254)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'population or phase'):
                p.physical(dict(x, **change))
        # A founder can act on its fatal tick but never on a 513th tick.
        y = dict(row(1, p.STATIC, 513), births=0)
        with self.assertRaisesRegex(ValueError, 'population or phase'):
            p.physical(dict(y, decisions=512*256+1, rest=512*256+1))

    def test_both_signed_tails_and_early_deaths(self):
        for i, y in enumerate((4, -3)):
            x = self.rows[2*i+1]
            x.update(gathers=2, move1=1, good=1, bad=1, risk=1, earned=4, lost=3, sites=1,
                     relocated=1, returns=1, revisits=1, repeated_yield=y, returning_yield=y,
                     births=1, births_with_memory=1, first_memory=10, memory_changes=1, probes=1,
                     different=1, favors=1-i, avoids=i, gather_rest_changes=1,
                     immediate_gain=3*(1-i), immediate_loss=4*i)
            x["rest"] -= 3
        self.rows[5]["probes"] = 1
        report = self.read(self.rows)
        for kind, event in report["arms"][p.MOVING]["events"].items():
            self.assertEqual((event["positive"], event["negative"]), ([1], [2]))
            self.assertEqual(event["zero"], int(kind == "lag3"))
        self.assertEqual(report["arms"][p.MOVING]["entry"], 0)
        self.assertTrue({1, 2} <= {x["seed"] for x in report["followup"]})

    def test_reject_incomplete_inconsistent_or_unassigned(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.read(rows)
        for k, v in (("seed", 7), ("field", 999), ("arm", "fixed"), ("active", 1), ("at4800", 1),
                     ("challenge_births", 1), ("sampled", 0), ("favors", 1), ("earned", 1),
                     ("returning_yield", -1), ("revisits", 1), ("alterations", 1), ("immediate_gain", 8),
                     ("state3_sha256", "0"*64), ("normal_prior_sha256", "0"*64), ("entry_units", 1)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.read([{**self.rows[0], k: v}, *self.rows[1:]])
        self.table.write_text("invalid")
        with self.assertRaises(ValueError):
            self.read(self.rows)
        self.plan(name="d4-b01")
        with self.assertRaisesRegex(ValueError, "block drift"):
            self.read(self.rows)
