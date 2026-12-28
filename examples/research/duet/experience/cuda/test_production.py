"""Integration tests with command doubles and saved rows. No world simulation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import backend
import build
import mission
import production as p
from test_backend import PROGRAM

UUID = "GPU-00000000-0000-0000-0000-000000000001"
HERE = Path(__file__).resolve().parent


def stubs(folder):
    """Actual child processes, including compile commands, with deterministic outputs."""
    shebang = f"#!{sys.executable}\n"
    driver = folder / "nvidia-smi"
    driver.write_text(shebang + f'''
import sys, os
assert sys.argv[1:3] in (["-i", "0"], ["-i", "{UUID}"])
print("{UUID},STUB,STUB,"+os.environ.get("TEST_ARCH","7.5")+",6144,5500,45,0")
''')
    host = folder / "host-cxx"
    host.write_text(shebang + '''
import sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("STUB CXX")
else:
    assert "-c" in sys.argv and "-DDUET_REFERENCE" not in sys.argv
    Path(sys.argv[sys.argv.index("-o")+1]).write_bytes(b"host object stub")
''')
    saved = {" ".join(row.split()[:7]): row for row in mission.historical()}
    runner = shebang + PROGRAM.split("\n", 1)[1]
    runner = runner.replace('gpu = sys.argv[0].endswith("runner")', 'gpu = True')
    runner = runner.replace('(1, 8, 32)', '(1, 8, 32, 64)').replace("GPU-f00d", UUID)
    runner = runner.replace("fields[5], 1050", "fields[5], min(1050, 512*int(fields[5]))")
    runner = runner.replace("for line in rows:", f'''
saved = {saved!r}
import io, contextlib, json
from pathlib import Path
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    for line in rows:
        if line in saved:
            print(saved[line])
            continue
'''.rstrip())
    # Indent the remaining original loop body after the saved fixture check.
    before, body = runner.split("    fields = line.split()", 1)
    runner = before + "        fields = line.split()" + "\n".join(
        ("    "+line if line else "") for line in body.split("\n"))
    runner += '''
output = capture.getvalue()
vector = Path(sys.argv[0]).parent.name == "vector4"
k = int(sys.argv[-1])
if vector and os.environ.get("TEST_BAD_PARITY") and rows[0].endswith("1 1"):
    lines = output.splitlines()
    fields = lines[0].split()
    fields[-1] = str(int(fields[-1])+1)
    lines[0] = " ".join(fields)
    output = "\\n".join(lines)+"\\n"
if vector and os.environ.get("TEST_SPLIT") and len(rows) > 18:
    sys.exit(75)
if vector and not os.environ.get("TEST_NO_STATS"):
    roots = {}
    challenge = 0
    seeds = set()
    for line in output.splitlines():
        v = list(map(int, line.split()))
        seeds.add(v[0])
        root = (v[0],v[1],v[5])
        assert roots.setdefault(root,v[7]) == v[7]
        challenge += v[28]
    n = 2
    weather = n*8 + min(n,len(seeds))*2048*k
    stats = dict(executed_ticks=sum(roots.values())+challenge,development_roots=len(roots),
                 terminal_readbacks=len(rows),extinct_siblings=0,pool_slots=n,pools=1,
                 launches=1,transition_blocks=1000000,generated_seed_ticks=1,
                 peak_explicit_bytes=n*(502300+32768)+weather,available_bytes=5500*2**20,
                 reserve_bytes=768*2**20,per_slot_extra_bytes=32768,weather_bytes=weather)
    if os.environ.get("TEST_BAD_STATS"):
        stats["executed_ticks"] += 1
    Path(os.environ["DUET_STREAM_STATS"]).write_text(json.dumps(stats))
print(output,end="")
'''
    compiler = folder / "nvcc"
    compiler.write_text(shebang + f'''
import sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("STUB NVCC")
else:
    assert "-arch=sm_75" in sys.argv
    path = Path(sys.argv[sys.argv.index("-o")+1])
    if path.parent.name == "vector4":
        assert {list(p.FLAGS)!r} == [x for x in sys.argv if x.startswith(("-DSTREAM_", "-DSPRINT_", "-DFINAL_"))]
    path.write_text({runner!r})
    path.chmod(0o700)
''')
    for exe in (driver, host, compiler):
        exe.chmod(0o700)
    return dict(PATH=str(folder)+os.pathsep+os.environ["PATH"], CXX=str(host), CUDA_VISIBLE_DEVICES="0")


class ProductionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = stubs(self.root)
        self.run = self.root / "run"
        self.plan = self.root / "plan.txt"
        self.cases = list(mission.panel(3, True))
        self.plan.write_text("\n".join(self.cases)+"\n")

    def invoke(self, *args, error=None, **env):
        res = subprocess.run([sys.executable,"-BS",HERE/"production.py","--root",self.run,*args],
            text=True, capture_output=True, timeout=90, env={**os.environ, **self.env, **env})
        if error is not None:
            self.assertNotEqual(res.returncode,0,res.stdout)
            self.assertIn(error,res.stderr)
        else:
            self.assertEqual(res.returncode,0,res.stdout+res.stderr)
        return res.stdout

    def audit(self):
        return json.loads(self.invoke("--verify"))

    def test_new_campaign_resume_and_repeat(self):
        self.invoke("--plan",self.plan,"--max-width","13","--pause-after-batch")
        first = self.audit()
        self.assertEqual(first["completed"],13)
        self.assertLess(first["physical_world_ticks"], first["logical_world_ticks"])
        self.invoke("--max-width","26",TEST_SPLIT="1")
        done = self.audit()
        self.assertEqual(done["completed"],39)
        self.assertEqual(done["runner"],"vector4")
        self.assertLess(done["physical_world_ticks"],done["logical_world_ticks"])
        self.assertTrue(any(x.get("oom") for x in done["last_batch"]["calls"]))
        self.invoke(TEST_BAD_PARITY="1")  # completed repeats cannot run startup
        self.assertEqual(self.audit(),done)
        launches = [json.loads(path.read_bytes())["backend"] for path in self.run.glob("launch-*.json")]
        self.assertEqual(len(launches),2)
        for launch in launches:
            self.assertEqual(launch["runner"],"vector4")
            self.assertEqual([x["stage"] for x in launch["startup_checks"]],["one-tick","forward","reverse","archive-18"])
            self.assertEqual(launch["k"],64)
            self.assertEqual(launch["cap_mib"],2304)
        legacy = subprocess.run([sys.executable,"-BS",HERE/"campaign.py","--root",self.run,"--verify"],
                                capture_output=True,text=True,timeout=10)
        self.assertNotEqual(legacy.returncode,0)
        self.assertIn("Source changed",legacy.stderr)

    def test_parity_and_statistics_failure_do_not_commit(self):
        for env, error in (({"TEST_BAD_PARITY":"1"},"GPU/reference mismatch"),
                           ({"TEST_NO_STATS":"1"},"stream.json"),
                           ({"TEST_BAD_STATS":"1"},"invalid work accounting")):
            self.invoke("--plan",self.plan,error=error,**env)
            self.assertEqual(self.audit()["completed"],0)
            self.assertFalse(list((self.run/"chunks").glob("[0-9]*")))
        self.invoke("--plan",self.plan)
        self.assertEqual(self.audit()["completed"],39)

    def test_unsupported_architecture_fails_before_build(self):
        self.invoke("--plan",self.plan,error="promotion covers sm_75",TEST_ARCH="8.9")
        self.assertEqual(self.audit()["completed"],0)

    def test_receipt_tampering(self):
        self.invoke("--plan",self.plan)
        folder, = (self.run/"chunks").glob("[0-9]*")
        raw = (folder/"receipt.json").read_bytes()
        record = json.loads(raw)
        payload = (folder/"results.csv").read_bytes()
        self.assertEqual(p.receipt_physical(payload,record["last"]["calls"]),
                         (record["last"]["physical_ticks"],record["last"]["world_ticks"]))
        calls=record["last"]["calls"]
        calls[0]["physical_ticks"]+=1
        with self.assertRaisesRegex(ValueError,"child tick accounting mismatch"):
            p.receipt_physical(payload,calls)

    def test_scoped_environment(self):
        with patch.dict(os.environ,DUET_STREAM_BUDGET_MIB="3",DUET_STREAM_STATS="prior"):
            with self.assertRaises(RuntimeError),p.invocation_environment(2304,self.root/"stats"):
                self.assertEqual(os.environ["DUET_STREAM_BUDGET_MIB"],"2304")
                raise RuntimeError("test")
            self.assertEqual(os.environ["DUET_STREAM_BUDGET_MIB"],"3")
            self.assertEqual(os.environ["DUET_STREAM_STATS"],"prior")

    def test_full_rehearsal_wrapper(self):
        root = self.root/"rehearsal"
        res = subprocess.run([sys.executable,"-BS",HERE/"production.py","rehearse","--root",root],
            text=True,capture_output=True,timeout=90,env={**os.environ,**self.env})
        self.assertEqual(res.returncode,0,res.stdout+res.stderr)
        self.assertIn('"dry_run": "PASS"',res.stdout)
        self.assertIn('"completed": 512',res.stdout)


if __name__ == "__main__":
    unittest.main()


def test_duet_launchpad_resolves_the_frozen_profile_without_device_work(tmp_path):
    from engine.campaigns.baseline_v1 import BaselineDeclarationV1, BASELINE_PROFILE_ID
    from engine.campaigns.execution_front_door_v1 import (
        ExecutionRequestV2,
        _execution_authority_scope_v1,
        _profile_registry_for_plan_v1,
        _resolve_compiled_plan,
        verify_mechanical_execution_v1,
    )
    from vector4_provider import PROFILE, SOURCE, compile_panel, panel_spec

    assignments = tmp_path / "panel.txt"
    assignments.write_text("1 0 0 0 3 57600 14400\n1 1 0 0 3 57600 14400\n")
    output = tmp_path / "panel" / "run"
    spec = tmp_path / "campaign.json"
    spec.write_text(json.dumps(panel_spec(output, "followup", assignments, 10)))
    request = ExecutionRequestV2(
        purpose="engineering",
        campaign_spec=str(spec),
        baseline=BaselineDeclarationV1(BASELINE_PROFILE_ID, "development", ()),
    )
    plan, _, _, lifecycle_explicit = _resolve_compiled_plan(request, repo_root=HERE.parents[4])
    assert plan == compile_panel(output, "followup", assignments, 10)
    assert plan["resolved_profile"] == PROFILE
    assert plan["execution"]["total_ticks"] == 72000
    assert lifecycle_explicit
    registered, = _profile_registry_for_plan_v1(plan).profiles()
    native_source = subprocess.check_output(
        [sys.executable, "-BS", "-c", "import production; print(production.source_id())"],
        cwd=HERE, text=True,
    ).strip()
    assert registered.qualification_invariants["source"] == SOURCE == native_source
    assert (
        _execution_authority_scope_v1(purpose="engineering", plan=plan)
        == "engineering_unqualified_real_use"
    )
    assert _execution_authority_scope_v1(purpose="simulation", plan=plan) == "engineering_unqualified_real_use"
    preflight = dict(schema_version="eiel_campaign_preflight_v1",
                     plan_sha256=plan["plan_sha256"], ready_for_execution=True,
                     artifacts=[
                         dict(name=name, path=binding["path"], expected_sha256=binding["sha256"])
                         for name, binding in plan["artifacts"].items()
                     ])
    assert verify_mechanical_execution_v1(
        run_root=output, plan=plan, preflight=preflight
    )["status"] == "PASS"
