"""Check surviving source and challenge boundaries against their original frames."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
from struct import unpack_from
import sys
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening.gradual.audit import encode
from examples.research.duet.experience.origin_link import cohort, trace
from examples.research.duet.experience.origin_link.no_new import run
from examples.research.duet.experience.upkeep.run import require

HEADER = ["seed","phase","living","births","native_mutations","distinct_strands",
          "outside_source","bytes","sha256"]


def details(raw,seed,phase,ref,births,mutations):
    h = unpack_from("<19Q",raw)
    tick = 57600 if phase=="source" else 72000
    require(h[1]==h[5]==tick and h[3]==ref["active"] and h[4]==0 and h[13]==seed and
            h[10]==h[15]==births and h[11]==h[17]==mutations and h[2]==257+births and
            256+births==h[3]+h[16] and h[12]==h[18]==16*births,"native header")
    population = trace.snapshot(raw)
    width = deep = 0
    catalog = []
    for copies,state,age,readings in population.values():
        catalog.extend(copies)
        material = [trace.Material(w,dict(zip(trace.layout(w),v,strict=True)),{}) for w,v in copies]
        graph = trace.express(material)
        require(len(readings)==min(6,age) and trace.reconstruct(graph,len(state),readings)==state,
                "hidden state from true history")
        width += len(state)
        deep += cohort.deep(graph,len(state))
    require(len(population)==ref["active"] and width==ref["power"] and deep==ref["deep"],
            "frame census mismatch")
    return catalog


def extract(folder,seed,t,branches):
    source = None
    for phase in run.PHASES:
        ref = t[phase,24 if phase=="source" else 4]
        if not ref["active"]:
            continue
        raw = zlib.decompress((folder/f"{seed}.{phase}.z").read_bytes())
        phases = ("source",) if phase=="source" else ("source",phase)
        births,mutations = [sum(branches[p][key] for p in phases) for key in ("births","native_mutations")]
        strands = details(raw,seed,phase,ref,births,mutations)
        if phase=="source":
            source = set(strands)
        outside = sum(strand not in source for strand in strands)
        require(not outside or phase=="hard","new whole strand in frozen descendants")
        yield [seed,phase,len(strands)//2,births,mutations,len(set(strands)),outside,len(raw),sha256(raw).hexdigest()]


def check(blob,branches):
    reader = csv.reader(io.StringIO(blob.decode(),newline=""))
    require(next(reader,None)==HEADER,"frame header")
    names = set()
    for b in branches:
        phase = b["phase"]
        if phase=="source":
            source = b
            reference = {}
        if not b["end"]:
            continue
        row = next(reader,None)
        require(row is not None and len(row)==len(HEADER) and row[:2]==[str(b["seed"]),phase],
                "missing or unexpected living boundary")
        live,births,native,distinct,outside,size = map(int,row[2:-1])
        sha = row[-1]
        require(live==b["end"] and births==b["births"]+(source["births"] if phase!="source" else 0)
                and native==b["native_mutations"]+(source["native_mutations"] if phase!="source" else 0)
                and 0<distinct<=2*live and 0<=outside<=2*live and (phase=="hard" or not outside)
                and size>trace.NATIVE_BYTES and re.fullmatch("[0-9a-f]{64}",sha),"frame identity")
        if phase in ("third","fourth") and not b["altered"]:
            require(reference.get("frozen")==row[2:],"frame changed without score change")
        reference[phase] = row[2:]
        names.add(f'{b["seed"]}.{phase}.z')
    require(next(reader,None) is None,"trailing frame")
    return names
