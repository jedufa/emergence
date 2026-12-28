"""Small synthetic terminal fixtures only. No simulator calls or network access."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ingest import COLUMNS, HEADER, MIB, TrialError, import_trial
from ingest.__main__ import main


def case(action=0, field=3, law=0, alive=True, entry=True, **extra):
    r = dict.fromkeys(COLUMNS, 0)
    r.update(seed=7, mode=1, law=law, intervention=action, field=field, prefix=128,
             ticks=32, dev_ticks=128 if entry else 80, dev_decisions=8000,
             entry_active=int(entry), width=3*entry, deep=int(entry), entry_hash=2**64-1,
             active=int(entry and alive), final_hash=2**64-2,
             live_ticks=(32 if alive else 16) if entry else 0,
             decisions=(32 if alive else 16) if entry else 0, altered=int(action == 4 and entry))
    r.update(extra)
    return r


class TrialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.write([case(), case(4, alive=False)])

    def write(self, rows):
        def encode(columns):
            return "".join(" ".join(str(r[c]) for c in columns)+"\n" for r in rows).encode()
        (self.folder/"cases.txt").write_bytes(encode(COLUMNS[:7]))
        stdout = encode(COLUMNS)
        (self.folder/"stdout.txt").write_bytes(stdout)
        (self.folder/"results.csv").write_bytes(HEADER+stdout.replace(b" ", b","))
        roots = {(r["seed"], r["mode"]): r for r in rows}
        live = [r for r in rows if r["entry_active"]]
        dead = sum(not r["entry_active"] for r in roots.values())
        seeds = len({r["seed"] for r in rows})
        n = len(rows)+len(roots)
        weather = 8*n+2048*seeds*64
        self.s = dict(executed_ticks=sum(r["dev_ticks"] for r in roots.values())+
                      sum(r["live_ticks"] for r in live), peak_explicit_bytes=n*(502300+32768)+weather,
                      available_bytes=1024*MIB, reserve_bytes=768*MIB, per_slot_extra_bytes=32768,
                      sm_count=12, threads_per_sm=1024, threads_per_block=256,
                      development_blocks_per_sm=4, challenge_blocks_per_sm=4, pools=1, launches=20,
                      development_ms=1.5, challenge_ms=float(bool(live)),
                      generated_seed_ticks=128*seeds+32*len({r["seed"] for r in live}),
                      weather_bytes=weather, pool_slots=n, development_roots=len(roots),
                      challenge_windows=int(bool(live)), extinct_roots=dead,
                      extinct_siblings=len(rows)-len(live)-dead, terminal_readbacks=dead+len(live),
                      slot_exchanges=0, transition_blocks=2*len(roots)+len(live),
                      retired_transition_blocks=0)
        (self.folder/"stream.json").write_text(json.dumps(self.s))

    def test_summary(self):
        self.write([case(field=f, alive=f!=2) if a==0 else case(a, f, alive=f==2)
                    for f in range(3) for a in (0, 4)])
        q = import_trial(self.folder)
        self.assertEqual(q["work"]["executed_ticks"], 128+3*48)
        self.assertEqual(q["work"]["logical_ticks"], 6*128+3*48)
        c, = q["comparisons"]
        self.assertEqual((c["live_seeds"], c["live_fields"], c["live_pairs"]), (1, 3, 3))
        self.assertEqual((c["control_only_alive"], c["treated_only_alive"]), (2, 1))
        self.assertEqual((c["seeds_mixed"], c["seeds_repeated_control_only"]), (1, 1))
        self.assertNotIn(str(self.folder), json.dumps(q))
        self.assertNotIn(str(2**64-1), json.dumps(q))

    def test_extinct_siblings_do_not_count_as_ties(self):
        self.write([case(entry=False), case(4, entry=False)])
        q = import_trial(self.folder)
        self.assertEqual(q["work"]["extinct_siblings"], 1)
        self.assertEqual(q["work"]["executed_ticks"], 80)
        c, = q["comparisons"]
        self.assertEqual((c["prechallenge_extinct"], c["live_pairs"], c["both_dead"]), (1, 0, 0))

    def test_crossed_controls(self):
        self.write([case(a, law=l) for a in (0, 4) for l in (0, 2)])
        contrasts = import_trial(self.folder)["comparisons"]
        self.assertEqual([x["axis"] for x in contrasts], ["intervention"]*2+["law"]*2)
        self.assertTrue(all(x["both_alive"] == 1 for x in contrasts))
        self.assertEqual([x["zero_marker"] for x in contrasts], [0, 0, 1, 1])

    def test_standard_panel_and_published_output_guard(self):
        rows = [case(a, law=l, mode=m) for m in range(3)
                for l, a in [(0, 0), (2, 0), (0, 4)] + ([(0, 1), (0, 2)] if m else [])]
        self.write(rows + [case(field=5), case(field=5, law=2)])
        q = import_trial(self.folder)
        self.assertEqual(q["coverage"], dict(seed_field_groups=2, complete_standard_panels=1,
                                             standard_cases_absent=11, nonstandard_cases=0))
        with patch("ingest.FULL_PLAN", q["sha256"]["cases.txt"]):
            with self.assertRaisesRegex(TrialError, "published full panel"):
                import_trial(self.folder)

    def test_unmatched_exact_key(self):
        for changed in (dict(field=4), dict(law=2), dict(seed=0), dict(mode=0)):
            self.write([case(), case(4, **changed)])
            with self.assertRaisesRegex(TrialError, "missing control"):
                import_trial(self.folder)
            q = import_trial(self.folder, engineering=True)
            self.assertGreater(q["missing_control_matches"], 0)
            self.assertEqual(q["comparisons"], [])

    def test_malformed_rows_and_duplicate_worlds(self):
        for bad in (case(), case(4, entry_hash=8), case(4, altered=33), case(4, mode=3),
                    case(4, active=513), case(4, final_hash=2**64), case(4, ticks=33),
                    case(4, altered="01"), case(4, altered=-1), case(4, field=2**32)):
            self.write([case(), bad])
            with self.assertRaises(TrialError):
                import_trial(self.folder, engineering=True)

    def test_missing_extra_reordered(self):
        p = self.folder/"cases.txt"
        a, b = p.read_bytes().splitlines(keepends=True)
        for plan in (b+a, a, a+b+a, a+b[:-1]):
            p.write_bytes(plan)
            with self.assertRaises(TrialError):
                import_trial(self.folder)

    def test_missing_partial_files_and_changed_csv(self):
        for name in ("cases.txt", "stdout.txt", "results.csv", "stream.json"):
            f = self.folder/name
            original = f.read_bytes()
            f.unlink()
            with self.assertRaises(TrialError):
                import_trial(self.folder)
            f.write_bytes(original[:-1])
            with self.assertRaises(TrialError):
                import_trial(self.folder)
            f.write_bytes(original)
        f = self.folder/"results.csv"
        f.write_bytes(f.read_bytes().replace(b"seed", b"Seed"))
        with self.assertRaisesRegex(TrialError, "CSV"):
            import_trial(self.folder)

    def test_bad_stream(self):
        for change in (dict(pool_slots=False), dict(executed_ticks=1), dict(extra=0),
                       dict(peak_explicit_bytes=1), dict(transition_blocks=5),
                       dict(development_ms=float("nan")), dict(challenge_ms=0)):
            (self.folder/"stream.json").write_text(json.dumps({**self.s, **change}))
            with self.assertRaises(TrialError):
                import_trial(self.folder)
        (self.folder/"stream.json").write_text('{"k":1,"k":2}')
        with self.assertRaises(TrialError):
            import_trial(self.folder)

    def test_receipt_and_digest(self):
        hashes = import_trial(self.folder)["sha256"]
        d = self.folder/"diagnostic.json"
        m = dict(label=self.folder.name, variant="vector4", width=2, k=64, stream=self.s,
                 plan_sha256=hashes["cases.txt"], output_sha256=hashes["results.csv"],
                 executed_ticks=self.s["executed_ticks"], budget_mib=256,
                 peak_explicit_bytes=self.s["peak_explicit_bytes"])
        base = dict(schema="duet_final_benchmark_v1", status="complete", measurements=[m])
        d.write_text(json.dumps(base))
        q = import_trial(self.folder, diagnostic=d, plan_sha256=m["plan_sha256"],
                         output_sha256=m["output_sha256"])
        self.assertEqual(q["pinned_files"], ["cases.txt", "results.csv"])
        self.assertEqual(q["diagnostic_status"], "complete")
        for change in (dict(pending="trial"), dict(status="running"), dict(measurements=[m, m]),
                       dict(measurements=[dict(m, variant="all")]), dict(measurements=[]),
                       dict(measurements=[dict(m, output_sha256="changed")])):
            d.write_text(json.dumps({**base, **change}))
            with self.assertRaises(TrialError):
                import_trial(self.folder, diagnostic=d)
        self.write([case()])
        self.assertEqual(import_trial(self.folder)["worlds"], 1)
        with self.assertRaises(TrialError):
            import_trial(self.folder, plan_sha256=m["plan_sha256"])

    def test_cli(self):
        out, err = StringIO(), StringIO()
        with patch("sys.argv", ["ingest", str(self.folder)]), redirect_stdout(out):
            main()
        self.assertEqual(json.loads(out.getvalue()), import_trial(self.folder))
        with patch("sys.argv", ["ingest", "diagnostic_return.zip"]), redirect_stderr(err):
            with self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)
        self.assertIn("ZIP lacks rows", err.getvalue())
