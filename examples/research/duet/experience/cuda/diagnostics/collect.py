"""Combine diagnostic JSON reports for analysis; omit raw plans and logs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("runs",type=Path,nargs="+")
    a=p.parse_args()
    reports=[]
    for run in a.runs:
        report=run/"diagnostic.json"
        raw=report.read_bytes()
        record=json.loads(raw)
        if record.get("schema")!="emergence_duet_gpu_diagnostic_v1":
            raise ValueError(f"unrecognized report: {report}")
        reports.append((run.name,raw,record))
    with zipfile.ZipFile(a.out,"x",zipfile.ZIP_DEFLATED) as z:
        index=[]
        for i,(name,raw,record) in enumerate(reports):
            member=f"report-{i:02d}.json"
            z.writestr(member,raw)
            index.append(dict(member=member,run=name,mode=record["mode"],status=record["status"],
                              sha256=hashlib.sha256(raw).hexdigest()))
        z.writestr("index.json",json.dumps(index,indent=2)+"\n")
    print(a.out)


if __name__=="__main__":
    main()
