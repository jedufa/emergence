"""CPU-only integration test of the multi-world controller on Linux.

Compile a separate serial reference and replay the seven longer startup
controls. Temporary nvidia-smi and nvcc stand-ins route the GPU command to
that CPU executable. This exercises the real controller, builds, comparisons
and restart logic. It provides no evidence of CUDA behavior or throughput.

Run with python3 -BS integration_test.py in a fixed source snapshot.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import backend, build
else:
    import backend
    import build


CAMPAIGN = Path(__file__).resolve().with_name("campaign.py")
UUID = "GPU-00000000-0000-0000-0000-000000000001"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def install_stubs(directory, reference):
    # Isolate all simulated device commands in the temporary tree. Check
    # executable resolution before the controller is allowed to start.
    header = f"#!{sys.executable}\n"
    driver = directory / "nvidia-smi"
    driver.write_text(header + f"""
import sys
if sys.argv[1:3] not in (["-i", "0"], ["-i", "{UUID}"]):
    sys.exit("Unexpected device query")
print("{UUID},SIMULATION,STUB,8.9,8192,7168,45,0")
""")
    runner = header + f"""
import json, os, subprocess, sys
from pathlib import Path
if os.environ["CUDA_VISIBLE_DEVICES"] != "{UUID}" or sys.argv[1:] not in (
        ["--k", "1"], ["--k", "8"], ["--k", "32"]):
    sys.exit("Unexpected invocation")
root = Path(__file__).parent.parent
status = json.loads((root / "status.json").read_bytes())
if status["state"] == "running" and status["completed"] == 0:
    subprocess.run([sys.executable, "-BS", {str(CAMPAIGN)!r}, "--root", root, "--stop"],
                   stdout=subprocess.DEVNULL, check=True)
os.execv({str(reference)!r}, [{str(reference)!r}])
"""
    compiler = directory / "nvcc"
    compiler.write_text(header + f"""
import sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("SIMULATED NVCC")
elif "-arch=sm_89" in sys.argv:
    output = Path(sys.argv[sys.argv.index("-o") + 1])
    output.write_text({runner!r})
    output.chmod(0o700)
else:
    sys.exit("Unexpected compile command")
""")
    for path in (driver, compiler):
        path.chmod(0o700)
    os.environ.update(PATH=str(directory) + os.pathsep + os.environ["PATH"], CUDA_VISIBLE_DEVICES="0")
    require(build.compiler() == compiler and shutil.which("nvidia-smi") == str(driver),
            "Test commands are not executable. Use a different TMPDIR")


def exercise(work):
    source = build.source_id()
    _, reference = build.build(work / "baseline")
    install_stubs(work, reference)
    root = work / "run"
    plan = work / "controls.txt"
    cases = backend._controls(2417, 257)
    plan.write_text("\n".join(cases) + "\n")

    def cli(*args):
        p = subprocess.run([sys.executable, "-BS", CAMPAIGN, "--root", root, *args],
                           capture_output=True, text=True, timeout=900)
        if p.returncode:
            log = root / "campaign.log"
            raise RuntimeError(p.stdout + p.stderr + (log.read_text() if log.exists() else ""))
        if args[0] in ("--status", "--verify"):
            return json.loads(p.stdout)

    cli("--plan", plan, "--max-width", "3", "--detach")
    deadline = time.monotonic() + 120
    while (status := cli("--status"))["active"]:
        require(time.monotonic() <= deadline, "Detached test worker did not pause")
        time.sleep(0.25)
    require(status["state"] == "paused" and status["completed"] == 3, f"Bad pause {status}")
    require(cli("--verify")["completed"] == 3, "Incorrect committed prefix")
    cli("--max-width", "2")
    result = cli("--verify")
    require(cli("--status")["state"] == "complete" and result["completed"] == len(cases)
            and result["batches"] == 3, f"Bad restart {result}")
    cli("--plan", plan)
    require(cli("--verify") == result, "Complete run changed on repeated launch")
    launches = [json.loads(p.read_bytes()) for p in root.glob("launch-*.json")]
    require(len(launches) == 2 and all("SIMULATED NVCC" in x["compile_log"] for x in launches),
            "Missing simulation receipts")
    require(all(sum(len(p["cases"]) for p in x["backend"]["archive_checks"]) == 4
                for x in launches), "Missing deep memory checks")
    rows = b"".join((folder / "results.csv").read_bytes()[len(backend.HEADER):]
                    for folder in sorted((root / "chunks").iterdir()))
    direct = subprocess.run([reference], input=plan.read_bytes(), capture_output=True,
                            timeout=600, check=True)
    require(direct.stdout.replace(b" ", b",") == rows, "Published rows differ from serial CPU")
    require(build.source_id() == source, "Source changed during test")
    print(json.dumps(dict(simulated_gpu=True, source_id=source, completed=result["completed"],
                          world_ticks=result["world_ticks"], batches=result["batches"],
                          launches=len(launches), csv_rows_sha256=sha256(rows).hexdigest(),
                          reference_sha256=sha256(reference.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp).resolve())
