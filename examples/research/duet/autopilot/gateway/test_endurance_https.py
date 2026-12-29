"""Check the read-only qualification protocol with simulated time."""

from io import StringIO
import pytest
from . import endurance_https as probe


@pytest.mark.parametrize(
    "event", ["ok", "stale", "rollback", "upgrade", "timeout", "denied", "late"]
)
def test_elapsed_sampling_and_failures(event):
    elapsed = 0
    seen = []

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds + (60 if event == "late" and elapsed == 0 else 0)

    class Client:
        def call(self, operation):
            assert operation == "get_pipeline"
            seen.append(elapsed)
            if len(seen) == 2:
                if event == "timeout":
                    raise TimeoutError("private diagnostic")
                if event == "denied":
                    return 403, {"message": "private diagnostic"}
            return 200, dict(
                worker_fresh=event != "stale" or len(seen) != 2,
                enabled=True,
                revision=0 if event == "rollback" and len(seen) == 2 else len(seen),
                source_revision="b" * 40
                if event == "upgrade" and len(seen) >= 2
                else "a" * 40,
                items=["private diagnostic"],
            )

    report = StringIO()
    assert probe.observe(Client, report, clock=lambda: elapsed, sleep=advance) is (
        event == "ok"
    )
    assert len(seen) == {"denied": 2, "late": 192}.get(event, 193)
    if event == "ok":
        assert elapsed == 172800
        assert "193 of 193" in report.getvalue()
    assert "private diagnostic" not in report.getvalue()
