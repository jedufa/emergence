"""Small witnesses and archived controls. No simulation, raw archive or GPU needed."""
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from struct import pack
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import (
    analyze, confirm, first_birth, records, run, screen, split, unedited)
from examples.research.duet.experience.filters.inheritance.check import verify
from examples.research.duet.experience.filters.inheritance.history import replay
from examples.research.duet.experience.origin_link import trace


def carrier(extra=False):
    # Rows 0..2 are A, A-B, A-C. Row 3 listens to row 2. The optional
    # edge from row 1 makes compensation require a forbidden sign of +2.
    g = dict.fromkeys(trace.layout(4), 0)
    g.update({("input", 0): 1, ("input", 1): 1, ("input", 2): 1,
              ("edge", 1, 0): -1, ("edge", 2, 0): -1, ("edge", 2, 1): 1,
              ("edge", 3, 2): 1, ("edge", 3, 1): int(extra),
              ("motor", 1, 5): 1, ("motor", 2, 5): 1, ("motor", 3, 0): 1})
    return [(4, tuple(g.values())), (2, (0,)*len(trace.layout(2)))]


class EncodingTests(unittest.TestCase):
    def test_downstream_effect_and_limits_of_repair(self):
        pair = carrier()
        before = screen.circuit(pair)

        def probe(mode, group, histories):
            after = screen.circuit(screen.encode(pair, "joint", mode))
            return screen.compare(1, "joint", mode, before, after, group, histories)

        ordinary = probe("IR", "grid", screen.MATURE)
        self.assertGreater(ordinary["errors"], 0)
        self.assertEqual(ordinary["errors"], ordinary["side_effects"])
        self.assertEqual(probe("repair", "grid", screen.MATURE)["unit_errors"], 0)
        self.assertGreater(probe("repair", "early", screen.EARLY)["errors"], 0)
        self.assertIsNone(screen.encode(carrier(True), "joint", "repair"))
        self.assertEqual(pair, carrier())

    def test_sham_and_change_of_coordinates(self):
        pair = carrier()
        ir, invert, sham = [screen.encode(pair, "joint", m) for m in ("IR", "invert", "sham")]
        self.assertEqual(screen.circuit(pair), screen.circuit(sham))
        for side in (0, 1):
            self.assertEqual(screen.cost(screen.difference(pair, ir), side),
                             screen.cost(screen.difference(pair, sham), side))
        self.assertNotEqual(ir, invert)
        for hist in screen.EARLY + screen.MATURE + screen.STRESS:
            self.assertEqual(screen.contributions(screen.circuit(ir), hist, "joint"),
                             screen.contributions(screen.circuit(invert), hist, "joint"))
        with self.assertRaisesRegex(ValueError, "control changed"):
            screen.compare(1, "joint", "sham", screen.circuit(pair), screen.circuit(ir),
                           "grid", screen.MATURE)

    def test_invalid_allele_and_missing_copy(self):
        pair = carrier()
        n, bases = pair[0]
        with self.assertRaisesRegex(ValueError, "allele range"):
            screen.difference(pair, [(n, (4, *bases[1:])), pair[1]])
        with self.assertRaises(ValueError):
            screen.difference(pair, pair[:1])


class EvidenceTests(unittest.TestCase):
    def test_sham_preserves_the_observed_failed_identity_control(self):
        rows = analyze.audit(HERE/"data")
        archived = records.read(HERE/"data/episodes.csv")
        self.assertEqual([{k: str(v) for k, v in x.items()} for x in rows], archived)
        by_arm = {(r["field"], r["mode"]): r for r in rows}
        # Silent sites can clip a proposed mutation. Keep the actual differences.
        self.assertEqual([by_arm[k, "base"]["point_changes"] - by_arm[k, "sham"]["point_changes"]
                          for k in run.FIELDS], [5, 1, 8, 3, 1, 4, 2, 2, 2])
        self.assertTrue(all(by_arm[k, "base"]["alive"] == by_arm[k, "sham"]["alive"] == 0
                            for k in run.FIELDS))

    def test_boundary_offset_receipt_is_required_but_not_an_observation(self):
        # The first collection had this extra pair of binary offsets on stderr.
        # Build a small one-case stream from checked-in rows, with dummy frames.
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/"source").write_bytes(b"abc")
            (folder/"prefix").write_bytes(b"x")
            dev = verify.rows(HERE/"data/development.csv")[1:]
            windows = verify.rows(HERE/"data/windows.csv")[1:5]
            traces = verify.rows(HERE/"data/traces.csv")[1:6]
            rows = [r[1:] for r in dev] + [r[3:] for r in windows]
            (folder/"windows").write_text("".join(",".join(r)+"\n" for r in rows))
            body = "".join(",".join(r)+"\n" for r in traces)
            args = (folder, [(screen.SEED, "base")], sha256(b"abc").hexdigest(), sha256(b"x").hexdigest())
            (folder/"traces").write_text("3 3\n"+body)
            d, w, t = run.recover(*args)
            self.assertEqual((len(d), len(w), t), (24, 4, traces))
            for invalid in (body, "3 2\n"+body, "2 2\n"+body, "3 3\n"+body+body):
                (folder/"traces").write_text(invalid)
                with self.assertRaisesRegex(ValueError, "boundary offset|incomplete output"):
                    run.recover(*args)

    def test_impossible_ancestry_and_unscheduled_restoration(self):
        data = HERE/"data"
        dev = analyze.read(data/"development.csv", run.follow.HEADER)
        windows = analyze.read(data/"windows.csv", ["field", "mode", *run.follow.HEADER])
        traces = analyze.read(data/"traces.csv", run.CENSUS)
        for arm, part, column, value, reason in (
                ("IR", 1, "newborns", 0, "chronology"),
                ("IR", 1, "overlap", 103, "accounting"),
                ("IR", 2, "origins", 3, "ancestry"),
                ("IR", 2, "restored", 1, "unscheduled"),
                ("base", 1, "passed", 1, "lost marks")):
            with self.subTest(arm=arm, column=column):
                prefix = [str(screen.SEED), arm]
                w = [row for row in windows if row[:2] == prefix]
                t = [row.copy() for row in traces if row[:2] == prefix]
                t[part][run.CENSUS.index(column)] = str(value)
                with self.assertRaisesRegex(ValueError, reason):
                    analyze.summary(screen.SEED, dev, w, t, screen.SEED, arm)

    def test_ordinary_and_split_controls_include_extinctions(self):
        panel = records.read(HERE/"data/unedited.csv")
        other = records.read(HERE/"data/split.csv")
        with redirect_stdout(StringIO()):
            unedited.verify(panel)
            split.audit(other)
        self.assertEqual(Counter(x["arm"] for x in panel[4:] if int(x["live"])), {"intact": 24})
        self.assertEqual(Counter(x["arm"] for x in other[4:] if int(x["live"])),
                         {"intact": 24, "memory_only": 19})
        self.assertEqual((panel[0]["end_tick"], panel[0]["live"]), ("58763", "0"))
        with self.assertRaisesRegex(ValueError, "missing conditional history"):
            unedited.verify(panel[4:])
        other[0]["windows"] = "0"*64
        with self.assertRaisesRegex(ValueError, "changed control column windows"):
            split.audit(other)

    def test_first_success_window_identity_and_transmission(self):
        r = json.loads((HERE/"history/receipt.json").read_text())
        baseline = records.baseline()[4200141096, "intact"]
        raw = (HERE/"history/challenge.csv").read_bytes().split(b"\n", 1)[1]
        self.assertEqual(sha256(raw).hexdigest(), baseline["windows"])
        self.assertEqual(r["sha256"]["census4"], baseline["sha256"])
        final = records.read(HERE/"history/timeline.csv")[-1]
        self.assertEqual([int(final[k]) for k in ("live", "family", "copy0", "copy1",
                                                 "continuous", "unchanged", "both_and_carrier")],
                         [396, 396, 0, 792, 728, 253, 359])

    def test_newborn_from_donor_alleles_and_one_corrupted_byte(self):
        event = json.loads((HERE/"history/receipt.json").read_text())["birth"]
        ids = [(170573, 1), (170807, 0)]
        live = {}
        # The unchosen sides are deliberately empty. Incorrect donor draws
        # therefore fail even if the two native copies were identical.
        for (uid, h), bases in zip(ids, event["inherited"]["alleles"], strict=True):
            values = dict(zip(trace.layout(4), bases, strict=True))
            material = trace.Material(4, values, {k: (uid, h) for k, x in values.items() if x})
            pair = [verify.Strand(trace.Material(0, {}, {}), (uid, i), 0, set(), set()) for i in (0, 1)]
            pair[h] = verify.Strand(material, (uid, h), 0, set(), set())
            live[uid] = 57600, pair
        donors = [live[u][1][h] for u, h in ids]
        origin = dict(zip(ids, event["founders_and_depth"], strict=True))
        tape = pack("<Q", 171459) + b"".join(pack("<i52b", 4, *v) for v in event["newborn"]["alleles"])
        with patch.object(trace, "SEED", 4082144908):
            def check(data):
                current = live.copy()
                verify.offspring(BytesIO(data), 57600, 171459, (170573, 170807), current, Counter())
                return replay.birth(57600, ids, donors, current[171459][1], origin)
            reconstructed = check(tape)
            self.assertEqual(reconstructed["changes"], [(1, 45, 0, 1)])
            self.assertEqual(reconstructed["mutation_word"], 2655714307)
            self.assertEqual(reconstructed["newborn"]["taps"][2:], [(1,-1), (0,-1,1)])
            with self.assertRaisesRegex(ValueError, "child alleles differ"):
                check(tape[:-1]+bytes([tape[-1] ^ 1]))


def exact_sign(wins, losses):
    """Count two binomial tails independently with a rational probability recurrence."""
    n = wins + losses
    probability = tail = Fraction(1, 2**n)
    for k in range(min(wins, losses)):
        probability *= Fraction(n-k, k+1)
        tail += probability
    return min(Fraction(1), 2*tail)


class NewbornTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = records.read(HERE/"birth/episodes.csv")
        cls.second = [r for i in range(3) for r in records.read(HERE/f"confirm/episodes_{i}.csv")]

    def check_panel(self, module, rows, folder, keys, expected):
        with redirect_stdout(StringIO()):
            comparisons = module.audit(rows)
        archived = records.read(HERE/folder/"contrasts.csv")
        self.assertEqual([{k: str(v) for k, v in x.items()} for x in comparisons], archived)
        wins = {arm: {int(x["field"]) for x in rows if x["arm"] == arm and int(x["live"])} & keys
                for arm in module.MODES}
        self.assertEqual([(x["first"], x["second"]) for x in comparisons], list(expected))
        for row in comparisons:
            a, b = row["first"], row["second"]
            with self.subTest(first=a, second=b):
                # Count double successes separately from double failures.
                only_a, only_b = len(wins[a]-wins[b]), len(wins[b]-wins[a])
                both, neither = len(wins[a] & wins[b]), len(keys-wins[a]-wins[b])
                self.assertEqual((only_a, only_b, both, neither), expected[a, b])
                self.assertEqual((row["wins"], row["losses"], row["ties"]),
                                 (only_a, only_b, both+neither))
                raw = exact_sign(only_a, only_b)
                adjusted = min(1, len(expected)*raw)
                self.assertEqual((row["p"], row["adjusted"], row["passed"]),
                                 (float(raw), float(adjusted), int(adjusted < Fraction(1, 20))))
        return comparisons

    def test_initial_miss_excludes_27_familiar_fields(self):
        keys = {4190000019 + 11909*i for i in range(256)}
        self.assertEqual(len(self.first), (256+27)*5)
        self.assertEqual(set(first_birth.NEW), keys)
        comparisons = self.check_panel(first_birth, self.first, "birth", keys, {
            ("intact", "undo"): (4, 0, 0, 252),
            ("isolated", "frozen"): (38, 0, 0, 218),
            ("intact", "relocate"): (2, 14, 2, 238)})
        self.assertEqual((comparisons[0]["adjusted"], comparisons[0]["passed"]), (0.375, 0))
        fresh = [x for x in self.first if int(x["field"]) in keys]
        self.assertEqual(list(first_birth.contrasts(fresh)), comparisons)

    def test_distinct_confirmation_all_four_comparisons(self):
        keys = {4180000031 + 13709*i for i in range(512)}
        self.assertEqual(len(self.second), 512*6)
        self.assertEqual(set(confirm.KEYS), keys)
        self.assertFalse(keys.intersection(first_birth.NEW + unedited.FIELDS))
        comparisons = self.check_panel(confirm, self.second, "confirm", keys, {
            ("intact", "undo"): (14, 0, 0, 498),
            ("relocate", "intact"): (34, 13, 1, 464),
            ("isolated", "frozen"): (78, 0, 0, 434),
            ("isolated", "isolated_third"): (78, 0, 0, 434)})
        self.assertEqual([x["passed"] for x in comparisons], [1, 1, 1, 1])

    def test_seven_discordant_pairs_and_all_ties(self):
        # The same seven wins just clear a three-test correction but miss four.
        for module, keys, passed in ((first_birth, first_birth.NEW, 1), (confirm, confirm.KEYS, 0)):
            rows = [dict(field=k, arm=m, live=int(i < 7 and m == "intact"))
                    for i, k in enumerate(keys) for m in module.MODES]
            primary, *others = module.contrasts(rows)
            self.assertEqual((primary["p"], primary["passed"]), (1/64, passed))
            tied = next(x for x in others if x["second"] == "frozen")
            self.assertEqual((tied["ties"], tied["p"], tied["adjusted"], tied["passed"]),
                             (len(keys), 1, 1, 0))

    def test_confirmation_retains_relocation_exception(self):
        self.assertTrue(all(x["found"] == x["matched"] == "1" for x in self.second))
        isolated = [x for x in self.second if x["arm"] == "isolated" and int(x["live"])]
        for row in isolated:
            self.assertEqual(int(row["continuous"]), 2*int(row["live"]))
            self.assertEqual(row["live"], row["older"])
            self.assertEqual(row["live"], row["rise"])
        # One surviving relocation field has no terminal memory copy from either side.
        self.assertEqual([(int(x["field"]), int(x["live"]), int(x["other"])) for x in self.second
                          if x["arm"] == "relocate" and int(x["live"]) and x["copy0"] == x["copy1"] == "0"],
                         [(4186648896, 456, 912)])

    def test_invalid_confirmation_and_frozen_controls(self):
        with self.assertRaisesRegex(ValueError, "panel order"):
            confirm.audit([self.second[1], *self.second[1:]])
        for arm, field, value, reason in (
                ("intact", "altered", 1, "invalid trajectory"),
                ("isolated", "point_changes", 1, "unexpected memory mutation"),
                ("isolated_third", "up_attempts", 1, "unexpected memory mutation"),
                ("frozen", "down_attempts", 1, "unexpected memory mutation"),
                ("undo", "modified", 0, "event or terminal"),
                ("relocate", "found", 0, "event or terminal"),
                ("intact", "trace", "", "event or terminal"),
                ("intact", "continuous", 1, "event or terminal"),
                ("intact", "other", 1, "event or terminal")):
            with self.subTest(arm=arm, field=field):
                rows = self.second.copy()
                i = confirm.MODES.index(arm)
                rows[i] = {**rows[i], field: str(value)}
                with self.assertRaisesRegex(ValueError, reason):
                    confirm.audit(rows)

    def test_failed_control_in_initial_familiar_fields_is_checked(self):
        # These fields are excluded from inference but still have to replay.
        changed = dict(self.first[0], sha256="0"*64)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "changed control column sha256"):
            first_birth.audit([changed, *self.first[1:]])


if __name__ == "__main__":
    unittest.main()
