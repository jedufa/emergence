"""Diagnostic infrastructure checks; no CUDA or CPU world simulations."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import diagnose as d


class FakeDevice:
    fields = list(d.FIELDS)
    info = {"name":"synthetic GPU","uuid":"GPU-test","compute_cap":"7.5"}
    uuid = "GPU-test"

    def read(self):
        return {"memory.free":3679,"memory.used":2465,"memory.total":6144,
                "temperature.gpu":57,"utilization.gpu":100,"utilization.memory":42}

    def compute_count(self):
        return 1


class DiagnosticTest(unittest.TestCase):
    def test_plans(self):
        for workload in ("mixed","survivor","extinct"):
            plan=d.cases_for(520,1024,256,workload)
            self.assertEqual(len(set(plan)),520)
            self.assertTrue(all(x.endswith("1024 256") for x in plan))
        self.assertEqual(len(d.cases_for(128,128,32,"mixed")),128)

    def test_read_only_and_commit_receipts(self):
        archived=d.mission.historical()
        data=d.backend.HEADER+("\n".join(archived)+"\n").replace(" ",",").encode()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            c=p/"campaign"
            c.mkdir()
            rows=list(csv.DictReader(io.StringIO(data.decode())))
            ticks=sum(int(r["dev_ticks"])+int(r["live_ticks"]) for r in rows)
            r=dict(start=0,count=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                   last={"world_ticks":ticks},seconds=10,time=100)
            raw=json.dumps(r).encode()
            folder=c/"chunks"/("000000000000-"+hashlib.sha256(raw).hexdigest())
            folder.mkdir(parents=True)
            (folder/"receipt.json").write_bytes(raw)
            (folder/"results.csv").write_bytes(data)
            status={"state":"running","manifest":"m","completed":18,"total":100,
                    "world_ticks":ticks,"batches":1}
            (c/"status.json").write_text(json.dumps(status))
            files_before={x: x.read_bytes() for x in c.rglob("*") if x.is_file()}
            rec=d.receipt_metrics(c)
            self.assertEqual(rec[0]["logical_ticks"],ticks)
            self.assertEqual(rec[0]["worlds"],18)
            out=p/"out"
            out.mkdir()
            report=d.Report(out,"observe",FakeDevice())
            args=SimpleNamespace(seconds=0,interval=2,campaign_root=c,service="")
            d.observe(FakeDevice(),args,report)
            report.finish("complete")
            self.assertEqual(files_before,{x:x.read_bytes() for x in c.rglob("*") if x.is_file()})
            with zipfile.ZipFile(out/"diagnostic_return.zip") as z:
                self.assertEqual(z.namelist(),["diagnostic.json"])
                val=json.loads(z.read("diagnostic.json"))
                self.assertEqual(val["recent_verified_receipts"][0]["logical_ticks"],ticks)
                self.assertEqual(len(val["samples"]),1)
            with self.assertRaises(RuntimeError):
                d.guard(FakeDevice(),args)
            d.guard(FakeDevice(),args,probe=True)
            # Do not silently use corrupted evidence.
            (folder/"results.csv").write_bytes(data+b"x")
            with self.assertRaises(ValueError):
                d.receipt_metrics(c)

    def test_profile_csv_formats(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"metrics.csv"
            p.write_text('==PROF==\n"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","k","sm__a","%","42.5"\n')
            self.assertEqual(d.parse_profile(p)[0]["value"],"42.5")
            p.write_text('"ID","Kernel Name","sm__a","dram__b"\n"","","%","byte"\n"0","k","40","1024"\n')
            rows=d.parse_profile(p)
            self.assertEqual([(r["metric"],r["unit"],r["value"]) for r in rows],
                             [("sm__a","%","40"),("dram__b","byte","1024")])

    def test_timeout_and_child_evidence(self):
        # A harmless sleeping process stands in for a runaway GPU command.
        import sys
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            args=SimpleNamespace(campaign_root=None)
            with self.assertRaises(TimeoutError):
                d.run_child([sys.executable,"-c","import time; time.sleep(20)"],p/"child",
                            b"",dict(),FakeDevice(),args,.1,probe=True)
            self.assertTrue((p/"child"/"samples.json").is_file())
            self.assertTrue((p/"child"/"stderr.txt").is_file())

    def test_probe_limits_and_report(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            report=d.Report(p,"probe",FakeDevice())
            args=SimpleNamespace(campaign_root=None,service="")
            with patch.object(d,"compile_engines",return_value={"baseline":"base","all":"all"}), \
                 patch.object(d,"measure",return_value=(b"verified",{})) as m:
                d.probe(FakeDevice(),args,report)
                self.assertEqual(m.call_count,2)
                for call in m.call_args_list:
                    self.assertEqual(len(call.args[6]),128)
                    self.assertEqual(call.args[7:10],(32,128,15))
                    self.assertTrue(call.kwargs["probe"])


if __name__=="__main__":
    unittest.main()
