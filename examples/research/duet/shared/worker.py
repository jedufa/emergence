"""One fixed native call inside an admitted D2 provider, in an isolated process.

The process boundary releases native code and CUDA contexts before the shared
device lease. Only a normalized science request and a private output path pass
to the child. No command, source or compiler arguments come from the request.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .science import REPO, validate


# Fixed code, no interpolation. The child never owns admission or scheduling.
_CHILD = """
import json, sys
from pathlib import Path
from examples.research.duet.shared import runner
req = json.load(sys.stdin)
work = Path(sys.argv[1])
result = runner.run(req, work, req['wall_seconds'])
(work/'verified.json').write_text(json.dumps(result, allow_nan=False))
"""


def run(request, work: Path, check):
    deadline = time.monotonic() + request["wall_seconds"]
    with (work / "worker.log").open("xb") as log, subprocess.Popen(
        [sys.executable, "-B", "-c", _CHILD, str(work)],
        cwd=REPO, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as child:
        try:
            child.stdin.write(json.dumps(validate(request)).encode())
            child.stdin.close()
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("D2 wall budget expired")
                try:
                    code = child.wait(timeout=min(10, left))
                except subprocess.TimeoutExpired:
                    if child.poll() is None:
                        check(child.pid)
                    continue
                if code:
                    tail = (work / "worker.log").read_text(errors="replace").strip().splitlines()
                    raise ValueError(f"D2 worker failed ({code}): {tail[-1][:500] if tail else 'no detail'}")
                break
        except BaseException:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            raise
    path = work / "verified.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("Invalid D2 worker result")
    return json.loads(path.read_bytes())
