"""Only the historical process wall-clock limit may change."""
from unittest import TestCase
from unittest.mock import patch

from . import replay as native


class TimeoutTests(TestCase):
    def test_default_and_explicit_limit(self):
        for args, expected in (({}, 360), ({'timeout':2400}, 2400)):
            with patch.object(native.subprocess, 'run', side_effect=TimeoutError) as run:
                with self.assertRaises(TimeoutError):
                    native.capture('reader', 'target', {'seed':91}, {}, **args)
                run.assert_called_once_with(['reader', '91', 'target'], capture_output=True,
                                            text=True, timeout=expected)

    def test_zero_or_invalid_is_rejected(self):
        with patch.object(native.subprocess, 'run') as run:
            for d in (0, -1, True, 0.1, None):
                with self.assertRaises(ValueError):
                    native.capture(None, None, {}, {}, timeout=d)
            run.assert_not_called()
