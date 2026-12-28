"""Offline checks for the optional output counter. No vocabulary is fetched."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[2]/"tools/assist/output_tokens.mjs"
VOCABULARY = os.environ.get("EMERGENCE_O200K_BASE")


@unittest.skipUnless(NODE and VOCABULARY and Path(VOCABULARY).is_file(),
                     "requires Node and EMERGENCE_O200K_BASE pointing to the local o200k_base vocabulary")
class OutputTokens(unittest.TestCase):
    def measure(self, texts, vocabulary=VOCABULARY, success=True):
        with tempfile.TemporaryDirectory() as work:
            paths = [Path(work)/f"file {i}" for i in range(len(texts))]
            for path, data in zip(paths, texts):
                path.write_bytes(data.encode() if isinstance(data, str) else data)
            result = subprocess.run([NODE, SCRIPT, vocabulary, *paths],
                                    capture_output=True, timeout=30)
        if not success:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_o200k_cookbook_examples(self):
        # Published o200k_base counts in the OpenAI Cookbook.
        # https://github.com/openai/openai-cookbook/blob/db3144982aa26b87a9bdfb692b4fbedfdf8a14d5/examples/How_to_count_tokens_with_tiktoken.ipynb
        self.assertEqual(self.measure(["antidisestablishmentarianism", "2 + 2 = 4", "お誕生日おめでとう"]),
                         [6, 7, 8])

    def test_exact_files_and_ordinary_text(self):
        # Small fixtures independently checked by exhaustive byte-pair minimization.
        # Punctuation can absorb a following LF. A bare LF adds one token to a word.
        examples = [
            ("", 0), ("a", 1), ("a\n", 2), (".\n", 1), ("\n \n", 1), ("\t  ", 1),
            ("\t  a", 2), ("\r\n", 1), ("Hello, world!\n", 4), ("1234567890", 4),
            ("12 345 6", 5), ("I've", 1), ("\ufeff", 1), ("\u0085", 2), ("🙂", 1),
            ("e\u0301", 2), ("é", 1), ("<|endoftext|>", 7), ("a"*8192, 1024),
        ]
        self.assertEqual(self.measure([s for s, _ in examples]), [n for _, n in examples])

    def test_damaged_vocabulary_and_non_utf8_rejected(self):
        self.assertIn(b"checksum mismatch", self.measure(["a"], SCRIPT, success=False))
        self.measure(["valid", b"\xff"], success=False)
