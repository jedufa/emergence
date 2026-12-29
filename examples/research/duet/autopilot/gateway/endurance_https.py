"""One bounded read-only 48-hour gateway check using the existing ERG client."""

import argparse
from pathlib import Path
import os
import time

from . import panel
from .client import Client

INTERVAL = 900
SAMPLES = 48 * 3600 // INTERVAL + 1


def observe(load_client, report, *, clock=time.monotonic, sleep=time.sleep):
    start = clock()
    revision = None
    source = None
    good = 0
    worst = 0.0
    for index in range(SAMPLES):
        due = start + INTERVAL * index
        if clock() < due:
            sleep(max(0, due - clock()))
        began = clock()
        outcome = "ok"
        details = ""
        if began - due > 30:
            outcome = "late"
        else:
            try:
                client = load_client()
                status, page = client.call("get_pipeline")
                if status in {401, 403}:
                    outcome = "access denied"
                elif status != 200:
                    outcome = f"HTTP {status}"
                else:
                    if source is not None and source != page["source_revision"]:
                        outcome = "source changed"
                    if revision is not None and page["revision"] < revision:
                        outcome = "revision regressed"
                    if not page["worker_fresh"] or not page["enabled"]:
                        outcome = "worker stale or disabled"
                    revision = max(revision or 0, page["revision"])
                    source = page["source_revision"]
                    details = f"revision {page['revision']} on {source}"
            except Exception as error:
                # The response, request, token and experiment identities are private.
                outcome = type(error).__name__
        elapsed = clock() - began
        worst = max(worst, elapsed)
        good += outcome == "ok"
        report.write(f"- {panel.utc(time.time())} {outcome} {elapsed:.3f}s {details}\n")
        report.flush()
        if outcome == "access denied":
            break
    seconds = clock() - start
    passed = good == SAMPLES and seconds >= 48 * 3600
    report.write(
        f"\n{'Passed' if passed else 'Incomplete'}. {good} of {SAMPLES} checks passed "
        f"over {seconds:.1f}s. Longest sample took {worst:.3f}s. "
        "The check samples authenticated reads only. Availability between samples, "
        "restart recovery and sustained GPU execution are unmeasured.\n"
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)

    def authenticated():
        client = Client.from_config(args.config)
        if client.base != "https://pmcontrolworkbench.com":
            raise ValueError("unexpected gateway origin")
        return client

    with args.report.open("x") as stream:
        stream.write(
            "# ERG authenticated HTTPS endurance\n\n"
            f"Client revision {panel.source_revision()}. One read every 15 minutes.\n\n"
        )
        if not observe(authenticated, stream):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
