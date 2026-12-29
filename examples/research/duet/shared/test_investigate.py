"""Synthetic producer and front-door receipts. No native launch or provider call."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..autopilot.consult import broker
from ..autopilot.reliability import JournalError
from ..eimf import profile
from ..eimf.records import digest, encode, load
from . import science
from .investigate import _casebook, _proposal, assess, investigate


def panel():
    req = load(Path(__file__).with_name("request.json"))
    return dict(req, arms=["active", "masked"], total_ticks=2, checkpoint_ticks=[1])


def worlds(req):
    # A two-state diagnostic switch. The second founder always keeps UID 1's
    # state-zero action. The masked arm of the first founder goes extinct.
    out = []
    for origin in req["origins"]:
        for arm in req["arms"]:
            changed = origin == req["origins"][0] and arm == "active"
            extinct = origin == req["origins"][0] and arm == "masked"
            genome = [1]*72 + [0]*24
            if origin == req["origins"][0]:
                genome[77] = 5
            history = []
            if req["trace"]:
                for tick in range(2):
                    alive = not (extinct and tick == 1)
                    gather = changed and tick == 1
                    history.append(dict(uid=1, tick=tick, cue=1, state_before=tick, state_after=1,
                                        action=5 if gather else 0, masked_action=0, feedback=int(gather),
                                        observed_feedback=int(gather), energy_before=20-tick,
                                        energy_after=19-tick if alive else None, alive=alive, genome=genome))
            out.append(dict(origin=origin, arm=arm, ticks=2, alive=int(not extinct), deaths=int(extinct),
                            births=0, mutations=0, paid=0, digest=digest(history), history=history))
    return out


class Evidence(unittest.TestCase):
    def test_paired_histories_and_registered_assessments(self):
        req = panel()
        rows = worlds(req)
        a = assess(req, rows)
        b = assess(dict(req, backend="cuda"), list(reversed(rows)))
        self.assertEqual(a["candidate"]["first_tick"], 1)
        self.assertEqual(a["counterevidence"][0]["changed"], 0)
        self.assertTrue(a["assignments"][1]["extinct"])
        self.assertIsNone(a["assignments"][1]["uid1"][-1][-2])
        self.assertEqual(len(a["detached"]["cases"][0]["probes"]), 36)
        self.assertEqual(a["detached"], b["detached"])
        self.assertFalse(a["detached"]["mutation"] or a["detached"]["reproduction"])
        replay = profile.reduce(a["profile_input"])["waves"][0]["results"]
        self.assertEqual(replay, a["assessment"])
        for key in ("HIST-01", "REV-01"):
            self.assertEqual(replay[key]["state"], "INSUFFICIENT_EVIDENCE")
            self.assertNotEqual(replay[key]["route"], b["assessment"][key]["route"])
            self.assertEqual(replay[key]["studies"][0]["endpoints"],
                             b["assessment"][key]["studies"][0]["endpoints"])

    def test_missing_trace_is_not_negative_evidence(self):
        for req in (dict(panel(), trace=False), dict(panel(), arms=["masked"])):
            result = assess(req, worlds(req))
            self.assertEqual(result["assessment"], "NOT_ASSESSED")
            self.assertIsNone(result["candidate"])

    def test_fail_closed(self):
        req = panel()
        rows = worlds(req)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                assess(req, bad)
        for key, value in (("uid", 2), ("tick", 0), ("state_before", 0), ("state_after", 0),
                           ("observed_feedback", 0), ("genome", [0]*96), ("alive", False),
                           ("energy_before", 401), ("action", 7), ("masked_action", True)):
            bad = deepcopy(rows)
            bad[0]["history"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                assess(req, bad)

    def test_consultation_cannot_change_comparison(self):
        result = assess(panel(), worlds(panel()))
        snapshot = _casebook(dict(result, assessment_sha256=digest(result)), 2)
        default = _proposal(snapshot, None)
        for err in (broker.BrokerError("timeout"), broker.BrokerError("unavailable")):
            with patch.object(broker, "call", side_effect=err):
                decision = _proposal(snapshot, {})
                self.assertEqual(decision["consultation"], err.code)
                self.assertEqual(default["decision"], decision["decision"])
        for extra in (dict(groups=2), dict(operation="other"), dict(revision="stale")):
            with patch.object(broker, "call", return_value=(encode(dict(default["decision"], **extra)), {})):
                self.assertEqual(default["decision"], _proposal(snapshot, {})["decision"])
        valid = dict(default["decision"], note="A new field may reverse the effect.")
        with patch.object(broker, "call", return_value=(encode(valid), {})):
            self.assertEqual(_proposal(snapshot, {})["decision"], valid)


class Investigation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.opt = dict(request=panel(), directory=self.root/"journal", backend="cuda",
                        field=12122, budget=12, experimental=True)
        self.calls = []
        mock = patch.object(science, "run", self.run_fixture, create=True)
        mock.start()
        self.addCleanup(mock.stop)

    def run_fixture(self, req, *, resume_root, on_start):
        self.calls.append((req["backend"], resume_root))
        root = self.root / str(req["field"])
        on_start(root)
        if req["backend"] == "cuda" and resume_root is None:
            raise TimeoutError("lost reply")
        report = root.with_suffix(".md")
        report.write_text(digest(req), encoding="utf-8")
        rows = worlds(req)
        return dict(ok=True, status="COMPLETED", cleanup="COMPLETED", result=dict(worlds=rows),
                    semantic_sha256=science.semantic_sha256(req), execution_sha256=science.execution_sha256(req),
                    assessment=assess(req, rows), report_path=str(report))

    def test_pause_resume_and_audit(self):
        proposed = investigate(**self.opt, pause=True)
        self.assertEqual(proposed["status"], "PROPOSED")
        self.assertEqual(proposed["used"], 8)
        self.assertEqual(proposed["followup_request"]["arms"], ["active", "masked"])
        self.assertFalse(proposed["proposal"]["estimate"]["scheduled"])
        with self.assertRaises(TimeoutError):
            investigate(**self.opt)
        with self.assertRaises(JournalError):
            investigate(**dict(self.opt, backend="cpu"))
        with self.assertRaises(ValueError):
            investigate(**self.opt, audit=True)
        result = investigate(**self.opt)
        self.assertEqual(result["remaining"], 0)
        self.assertEqual(result, investigate(**self.opt, audit=True))
        self.assertEqual(result, investigate(**self.opt))
        self.assertEqual(self.calls, [("cpu", None), ("cuda", None), ("cuda", self.root/"12122")])
        (self.root/"12122.md").write_text("edited", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "report changed"):
            investigate(**self.opt, audit=True)

    def test_reject_unauthorized_or_out_of_budget(self):
        for extra in (dict(budget=11), dict(field=panel()["field"]), dict(experimental=False)):
            with self.assertRaises(ValueError):
                investigate(**dict(self.opt, **extra))
        self.assertEqual(self.calls, [])

    def test_exact_terminal_retirement_only(self):
        from engine.campaigns import root_retirement
        from . import investigate as owner

        runtime = self.root / "causyl-runtime"
        journals = runtime / "duet-investigations"
        options = dict(self.opt)
        options.pop("directory")
        with patch.object(owner, "JOURNALS", journals), patch.object(
            root_retirement, "CANONICAL_RUNTIME_ROOTS", frozenset({runtime})
        ):
            study = "d2-test"
            with self.assertRaises(ValueError):
                owner.mission("../d2-test", **options)
            state = owner.mission(study, pause=True, **options)
            self.assertEqual(state["cleanup"], "PRESERVED")
            with self.assertRaises(TimeoutError):
                owner.mission(study, **options)
            self.assertTrue((journals/study/"journal.json").is_file())
            done = owner.mission(study, **options)
            self.assertEqual(done["cleanup"], "COMPLETED")
            self.assertEqual(done, owner.mission(study, audit=True, **options))
            self.assertEqual(done, owner.mission(study, **options))
            self.assertEqual([p.name for p in journals.iterdir()], [study+".md"])
            self.assertEqual(len(self.calls), 3)
            with self.assertRaisesRegex(ValueError, "stale"):
                owner.mission(study, **dict(options, field=787))
