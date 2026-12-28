"""Contract, stale delivery and graph boundary checks without a provider."""

from copy import deepcopy
from hashlib import sha256
import unittest

from consult.contract import StaleReply, compile_plan, digest, dumps, loads, validate


class ContractTest(unittest.TestCase):
    def setUp(self):
        correlation = dict(request_id="r", attempt_id="r-2", snapshot_sha256="b" * 64)
        self.request = dict(**correlation, evidence={"obs": {}, "control": {}}, survey="s",
                            target=[1, 0, -1, 1, 0, 0, 0], target_handle="obs")
        self.base = dict(**correlation, version=1, evidence=["obs"])
        self.repeat = dict(template="mechanism.v1", source="s", fields="unused", id="a")
        self.new = dict(template="survey.v1", founders=4, range="unused", id="b")
        self.follow = dict(self.repeat, source="b", id="c")
        self.proposal = dict(**self.base, action="propose", analysis="matched_removal.v1",
                             hypothesis="H1", alternative="H2", prediction="Removal loses survival on both eligible fields.",
                             falsifier="An informative matched field retains survival after removal.",
                             experiments=[self.repeat, self.follow, self.new])

    def check(self, reply):
        return validate(dumps(reply).encode(), self.request)

    def test_wire(self):
        obj = {"z": [True, None], "a": "é"}
        wire = '{"a":"é","z":[true,null]}'.encode()
        self.assertEqual(dumps(obj).encode(), wire)
        self.assertEqual(digest(obj), sha256(wire).hexdigest())
        self.assertEqual(loads(wire), obj)
        self.assertEqual(loads(b'0'.ljust(65536)), 0)
        for data in (b'0'.ljust(65537), b'{"a":{"x":1,"x":1}}', b'NaN', b'-Infinity',
                     b'1e400', b'\xff', br'"\ud800"', b'[' * 17 + b']' * 17, b'[' * 3000):
            with self.subTest(prefix=data[:12]), self.assertRaises(ValueError):
                loads(data)
        with self.assertRaises(ValueError):
            dumps({1: "not a string"})

    def test_correlations(self):
        for key in ("request_id", "attempt_id", "snapshot_sha256"):
            with self.subTest(key=key), self.assertRaises(StaleReply):
                self.check(dict(self.proposal, **{key: "x"}))

    def test_other_actions(self):
        for act in ("abstain", "request_capability"):
            msg = dict(self.base, action=act, reason="insufficient coverage", description="missing data")
            self.assertEqual(self.check(msg), msg)
            with self.assertRaises(ValueError):
                compile_plan(msg, self.request, 0, 0, 10)
        read = dict(self.base, action="request_evidence", reason="check", handles=["control"])
        self.assertEqual(self.check(read), read)
        for handles in ([], ["foreign"], ["obs", "obs"], "obs", [[]]):
            with self.assertRaises(ValueError):
                self.check(dict(read, handles=handles))

    def test_invalid_reply(self):
        for change in (dict(evidence=[]), dict(evidence=["control"]), dict(evidence=["unknown"]),
                       dict(action=[]), dict(reason="extra"), dict(version=True), dict(version=1.0),
                       dict(analysis="score.v1"), dict(prediction="survival"), dict(falsifier="loss"), dict(hypothesis="a" * 2049)):
            with self.subTest(keys=change.keys()), self.assertRaises(ValueError):
                self.check(dict(self.proposal, **change))
        for key in self.proposal:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check({k: v for k, v in self.proposal.items() if k != key})
        self.request["target"] = None
        with self.assertRaises(ValueError):
            self.check(self.proposal)

    def test_graph(self):
        a, b, c = self.repeat, self.new, self.follow
        for nodes in ([], [b], [a, b], [c], [a, a], [dict(a, source="a")],
                      [dict(a, source="c"), dict(c, source="a")],
                      [dict(a, source="../file")], [dict(a, id="s")], [dict(a, id="a/b")],
                      [dict(a, template="shell")], [dict(a, fields=1)], [dict(a, args=["flag"])],
                      [dict(b, range="42"), c], [dict(b, founders=0), c], [dict(b, founders=True), c],
                      [dict(b, founders=1.0), c], [dict(b, founders=10001), c],
                      [dict(a, id=f"n{i}") for i in range(9)]):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                self.check(dict(self.proposal, experiments=nodes))

    def test_compile(self):
        before = deepcopy(self.proposal)
        plan = compile_plan(self.proposal, self.request, 99996, 998, 4)
        self.assertEqual(self.proposal, before)
        self.assertEqual(plan, [
            dict(template="survey.v1", id="b", first=99996, n=4),
            dict(template="mechanism.v1", id="a", source="s", index=998),
            dict(template="mechanism.v1", id="c", source="b", index=999),
        ])
        for args in ((99997, 0, 4), (0, 999, 4), (0, 0, 3), (0, -1, 4), (False, 0, 4)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                compile_plan(self.proposal, self.request, *args)
        more = dict(self.proposal, experiments=self.proposal["experiments"] + [
            dict(self.new, id="d"), dict(self.follow, source="d", id="e")])
        with self.assertRaises(ValueError):
            compile_plan(more, self.request, 10, 0, 7)
        self.assertEqual(compile_plan(more, self.request, 10, 0, 8)[1]["first"], 14)
        repeat = dict(self.proposal, experiments=[self.repeat])
        self.assertEqual(compile_plan(repeat, self.request, 100000, 999, 0)[0]["index"], 999)
