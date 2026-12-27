"""A family line can persist after losing a physical circuit chromosome."""
import csv
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin import backward


def test_reverse_paths(tmp_path):
    exe=tmp_path/"graph"
    source=Path(__file__).with_name("backward_check.cpp")
    subprocess.run(backward.trace.FLAGS+[source,"-o",exe],check=True)
    raw=subprocess.check_output([exe],text=True)
    rows=list(csv.DictReader(raw.splitlines(),fieldnames=backward.FIELDS))
    assert [row["motif"] for row in rows]==["delta","motor"]
    for row in rows:
        assert row["children"]=="2" and row["carriers"]=="3"
        assert row["relatives"]=="4" and row["related_carriers"]=="3"
        assert row["strands"]=="3" and row["carrier_strands"]=="2"
        assert row["any_tick"]==row["continuous_tick"]=="1"
        assert row["unchanged_tick"]=="2"
