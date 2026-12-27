"""Exercise the dry-run handoff with simulated NVIDIA commands and fixed data.
No CUDA execution or CPU simulation. This tests plumbing only.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from . import backend, build, mission, test_backend
else:
    import backend
    import build, mission, test_backend


CAMPAIGN = Path(__file__).resolve().with_name("campaign.py")
UUID = "GPU-00000000-0000-0000-0000-000000000001"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def install_stubs(directory):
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
    rows = {" ".join(row.split()[:7]): row for row in mission.historical()}
    runner = header + test_backend.PROGRAM.split("\n", 1)[1].replace(
        'gpu = sys.argv[0].endswith("runner")', "gpu = True").replace("GPU-f00d", UUID)
    runner = runner.replace("for line in rows:", f"""saved = {rows!r}
for line in rows:
    if line in saved:
        print(saved[line])
        continue""")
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
    install_stubs(work)
    root = work / "rehearsal"
    cmd = [sys.executable, "-BS", HERE / "mission.py", "dry", "--root", root]
    for expected in (0, 512):
        out = subprocess.check_output(cmd, timeout=300, text=True)
        require('"dry_run": "PASS"' in out and f'"resumed_from": {expected}' in out, out)
    logs = [json.loads(p.read_bytes()) for p in (root/"run").glob("launch-*.json")]
    require(len(logs) == 2, "wrong launch count")
    for record in logs:
        require("SIMULATED NVCC" in record["compile_log"], "expected test driver")
        require("-DDUET_REFERENCE" not in record["compile_log"], "CPU simulation built")
        require(list(record["backend"]["binaries"]) == ["duet-gpu"], "unexpected binary")
    print("Simulated rehearsal passed, 512 rows, two launches, no CPU simulation.")


HERE = CAMPAIGN.parent
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp).resolve())
