"""Verify offline operator projections against the existing desk contract."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from . import review


AUTOPILOT = Path(__file__).resolve().parents[2]


def example(kind="history"):
    return dict(
        kind=kind, case_id="threshold-" + kind, title="Does history change the middle choice?",
        observation="Two histories produced identical choices at absolute tick 57,600.",
        rival="The available contrast may be too small.",
        verdict="No choice difference in this example.",
        limitation="An unobserved mechanism may still distinguish the histories.",
        next_test="Does a matched control change the contrast?", stop="Stop on loss of either copy.",
        change="A repeated difference would warrant a separate causal probe.",
        facts={"Tick": "57600", "Observed actions": "0, 0"},
        references={"data/input.json": "a" * 64, "measurements.json": "b" * 64},
        arms=["Reference", "Control"], ticks_per_arm=37, selection="Illustrative fixture only.",
    )


class Review(unittest.TestCase):
    def test_scoped_books_and_portable_page(self):
        for kind in ("history", "controls", "demo"):
            with self.subTest(kind=kind):
                brief = example(kind)
                files = review.render(brief)
                self.assertEqual(set(files), {"review/book.json", "review/Investigator.html",
                                              "review/Review.md"})
                shuffled = {k: (dict(reversed(v.items())) if type(v) is dict else v)
                            for k, v in reversed(brief.items())}
                self.assertEqual(files, review.render(shuffled))
                snapshot = json.loads(files["review/book.json"])
                book = snapshot["book"]
                self.assertEqual(book["cohorts"], [])
                self.assertIs(book["scheduled"], False)
                self.assertIs(book["execution_authority"], False)
                self.assertEqual(snapshot["revision"], review.contract.digest(book))
                case, = book["cases"]
                self.assertEqual(case["kind"], kind)
                self.assertEqual(case["chart"]["type"], "facts")
                self.assertEqual({x["label"]: x["value"] for x in case["chart"]["rows"]}, brief["facts"])
                self.assertEqual({x["path"]: x["sha256"] for x in case["sources"]}, brief["references"])
                self.assertEqual(case["proposal"]["arms"], brief["arms"])
                self.assertEqual(case["selection"], brief["selection"])
                page = files["review/Investigator.html"].decode()
                self.assertEqual(page, review.reader.render(snapshot))
                self.assertIn("connect-src 'none'", page)
                payload = re.search(r'type="application/json">(.*?)</script>', page, re.S)[1]
                self.assertEqual(json.loads(payload)["snapshot"], snapshot)
                report = files["review/Review.md"].decode()
                for key in ("title", "observation", "rival", "verdict", "limitation", "next_test",
                            "stop", "change", "selection"):
                    self.assertIn(brief[key], report)
                self.assertIn(snapshot["revision"], report)
                self.assertIn("74 ticks", report)
                self.assertIn("No work is scheduled", report)

    def test_real_desk_roundtrip(self):
        brief = example()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            files = review.render(brief)
            for name, body in files.items():
                (path / name).parent.mkdir(exist_ok=True)
                (path / name).write_bytes(body)
            book = path / "review/book.json"
            snapshot = review.contract.load(book)

            def desk(*args):
                output = subprocess.run([sys.executable, "-BS", "-m", "desk", "--book", str(book), *args],
                                        check=True, capture_output=True, timeout=15, cwd=AUTOPILOT)
                return json.loads(output.stdout)

            ident = brief["case_id"]
            self.assertEqual(desk("inbox"), review.contract.brief(snapshot))
            self.assertEqual(desk("show", ident)["evidence"], snapshot["book"]["cases"][0])
            draft = desk("draft", ident, "propose", "--groups", "2", "--note", "Check exposure.")
            path_to_draft = path / "draft.json"
            path_to_draft.write_text(json.dumps(draft), encoding="utf-8")
            receipt = desk("check", str(path_to_draft))
            self.assertEqual(receipt["challenge_tick_ceiling"], 148)
            self.assertEqual(receipt["controls"], brief["arms"])
            self.assertIs(receipt["scheduled"], False)
            for action in ("park", "instrument", "narrow"):
                decision = review.contract.create(snapshot, ident, action, "Preserve the limitation.")
                preview = review.contract.estimate(snapshot, decision)
                self.assertEqual(preview["branches"], 0)
                self.assertIs(preview["scheduled"], False)
            other = json.loads(review.render(example("demo"))["review/book.json"])
            with self.assertRaisesRegex(ValueError, "stale"):
                review.contract.estimate(other, draft)
            for name, body in files.items():
                self.assertEqual((path / name).read_bytes(), body)

    def test_content_cannot_become_markup_or_a_command(self):
        text = "</script><img src=x> | [Evidence](example)"
        files = review.render(dict(example(), facts={"Text": text}))
        self.assertNotIn(b"<img src=x>", files["review/Investigator.html"])
        self.assertIn(br"&lt;img src=x&gt; \| \[Evidence\]", files["review/Review.md"])
        self.assertIn(text.encode(), files["review/book.json"])
        for bad in (dict(kind="other"), dict(case_id="../bad"), dict(case_id="--help"), dict(facts={}),
                    dict(ticks_per_arm=True), dict(ticks_per_arm=0), dict(ticks_per_arm=1_000_001),
                    dict(references={"../outside": "a" * 64}), dict(references={"input": "bogus"}),
                    dict(arms=["a", "a"]), dict(scheduled=True), dict(command="untrusted")):
            with self.subTest(invalid=bad), self.assertRaises(ValueError):
                review.render(dict(example(), **bad))


if __name__ == "__main__":
    unittest.main()
