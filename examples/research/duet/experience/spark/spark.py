"""One historical W32 path. Trace early families and perturb one decision input at a time."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SEED=2001120458
WATCH=(203,231,232,234,263,281,318,338,347,348,359,362,363,367,374,376)
HEADER=("seed policy low scattered window first_birth first_descendant first_wide first_deep "
        "founder_pairs generations ticks decisions good bad earned lost gathers risk altered "
        "checks probes different favors avoids same weak births breeders active wide deep "
        "silent links copied power silent_power masked largest oldest additions deletions "
        "point_changes up_attempts down_attempts max_birth").split()


def build(path):
    """Check actions against the returned kernel arrays, with no simulator edits."""
    growth=HERE.parent/"growth"
    (path/"growth").mkdir()
    (path/"launch").mkdir()
    (path/"launch/start.hpp").write_bytes((HERE.parent/"launch/start.hpp").read_bytes())
    text=(growth/"field.hpp").read_text()
    anchor="        observer.after(z,tick);"
    if text.count(anchor)!=1:
        raise ValueError("unexpected growth observer interface")
    call="observer.verify(tick,id,site,actions,intake);"
    observe="        if constexpr (requires { "+call+" }) "+call+"\n"
    (path/"growth/field.hpp").write_text(text.replace(anchor,observe+anchor))
    exe=path/"trace"
    subprocess.run(["g++","-std=c++20","-O3","-fno-strict-aliasing","-DDUET_UNITS=2",
                    "-I",path/"launch","-I",growth,HERE/"trace.cpp","-o",exe],check=True)
    return exe

# These arms were chosen after inspecting the original trajectory.
FOUR=(203,231,232,234)
PULSES=((347,1,5,111),(318,1,3,150),(318,14,0,286),(362,14,5,296))
ARMS=([(i,16,-1,0) for i in FOUR]+
      [(i,f,-1,0) for i in (*FOUR,281,318,347,362) for f in (1,15)]+
      [(i,f,-1,t) for i,f,k,t in PULSES]+list(PULSES))
SHA="647b158d456dadabd9f6c84d4ba04ec62beb37942baddaa9b88e895c3e69ac7b"


def csv_rows(file):
    with file.open() as f:
        yield from csv.DictReader(f)


def table(file,rows):
    with file.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def historical(raw,archive):
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("the four published launch rows differ")
    if archive:
        lines=archive.read_bytes().splitlines(keepends=True)
        a=[s for s in lines if s.startswith(b"2001120458,1,0,0,")][:3]
        b=[s for s in lines if s.startswith(b"2001120458,1,1,0,")]
        if raw!=b"".join(a+b) or lines[0].decode().strip().split(",")!=HEADER:
            raise ValueError("unexpected launch.csv")


def profile(root):
    decisions={}
    for x in csv_rows(root/"choices.csv"):
        key=int(x["uid"]),int(x["tick"])
        v={k:int(s) for k,s in x.items()}
        scores=[v[f"score{k}"] for k in range(7)]
        if (key in decisions or scores.index(max(scores))!=v["action"]
                or scores[5]-scores[0]!=sum(v[f"gap{k}"] for k in range(16))+v["bias5"]-v["bias0"]):
            raise ValueError("invalid native choice")
        decisions[key]=v["action"]
    actual={(int(x["uid"]),int(x["tick"])):int(x["action"]) for x in csv_rows(root/"actual.csv")}
    if actual!=decisions:
        raise ValueError("shadow decisions differ from actual actions")
    return actual


def ancestry(root,rows):
    """Trace the founders independently through the recorded homolog choices."""
    family={}
    ancestors={}
    children=Counter()
    for x in csv_rows(root/"family.csv"):
        p={k:tuple(map(int,v.split())) if k.startswith("source") else int(v) for k,v in x.items()}
        uid=p["uid"]
        if uid!=len(family)+1:
            raise ValueError("missing UID")
        origin_mask=1<<uid if uid<=376 else 0
        if uid<=256:
            if p["born"] or p["a"] or p["b"] or p["depth"] or p["width"]!=1:
                raise ValueError("invalid founder")
        else:
            if p["energy"]!=30 or not 0<p["a"]<p["b"]<uid:
                raise ValueError("bad child")
            for h,name in enumerate(("a","b")):
                parent=family[p[name]]
                children[p[name]]+=1
                origin_mask|=ancestors[p[name]]
                if (parent["born"]>=p["born"] or parent["died"] and parent["died"]<=p["born"]
                        or parent["first"]>p["born"] or parent["paid_from"]<60):
                    raise ValueError("invalid parental history")
                for k,founder in enumerate(p[f"source{h}"]):
                    copy=(p[f"hap{h}"]>>k)&1
                    if parent[f"source{copy}"][k]!=founder:
                        raise ValueError("broken path to a founder")
        family[uid]=p
        ancestors[uid]=origin_mask
    if any(p["children"]!=children[uid] for uid,p in family.items()):
        raise ValueError("invalid offspring count")
    result=[]
    for t,row in zip((2400,4800,7200),rows,strict=True):
        living=[k for k,p in family.items() if p["born"]<=t and (not p["died"] or p["died"]>t)]
        born=[k for k,p in family.items() if t-2400<p["born"]<=t]
        breeders=[k for k in born if 0<family[k]["first"]<=t]
        if (len(living),len(born),len(breeders))!=(row["active"],row["births"],row["breeders"]):
            raise ValueError("ancestry disagrees with launch counters")
        blocks=Counter()
        alleles=Counter()
        for k in living:
            for h in (0,1):
                source=family[k][f"source{h}"]
                blocks.update(source)
                for locus,name in enumerate(("rest","gather")):
                    donor=source[locus]
                    alleles[name,donor]+=1
                    alleles["clean_"+name,donor]+=family[k][f"{name}{h}_intact"]
        for uid in range(1,377):
            mask=1<<uid
            result.append(dict(tick=t,uid=uid,
                living=sum(bool(ancestors[k]&mask) for k in living),
                breeders=sum(bool(ancestors[k]&mask) for k in breeders),
                blocks=blocks[uid],rest=alleles["rest",uid],gather=alleles["gather",uid],
                clean_rest=alleles["clean_rest",uid],clean_gather=alleles["clean_gather",uid]))
    return family,result


def invoke(exe,root,parts,arm,watch=()):
    args=" ".join(map(str,(parts,*arm,*watch)))+"\n"
    command=[exe] if root is None else [exe,root]
    raw=subprocess.check_output(command,input=args.encode())
    rows=[dict(zip(HEADER,map(int,row),strict=True)) for row in csv.reader(raw.decode().splitlines())]
    if len(rows)!=parts or any(r["seed"]!=SEED for r in rows):
        raise ValueError("unexpected episode")
    return raw,rows


def run(output,archive):
    output.mkdir()
    with tempfile.TemporaryDirectory() as work:
        scratch=Path(work)
        exe=build(scratch)
        raw,rows=invoke(exe,output,3,(0,-1,-1,0),WATCH)
        low,_=invoke(exe,None,1,(-1,16,-1,0))
        historical(raw+low,archive)
        (output/"original.csv").write_bytes((",".join(HEADER)+"\n").encode()+raw+low)
        actions=profile(output)
        family,counts=ancestry(output,rows)
        table(output/"transmission.csv",counts)
        direct=[i for i,p in family.items() if i>256 and p["b"]<=256]
        print("Founder-only children and number becoming parents",len(direct),
              sum(bool(family[i]["children"]) for i in direct),flush=True)
        results=[]
        for i,f,k,t in ARMS:
            _,stages=invoke(exe,scratch,3,(i,f,k,t),(i,))
            altered=profile(scratch)
            first=min((u for j,u in altered if (j,u) in actions and altered[j,u]!=actions[j,u]),default=0)
            if t and first!=t:
                raise ValueError("targeted choice failed to switch on schedule")
            entry=dict(uid=i,feature=f,action=k,pulse=t,first_change=first,
                       original=actions.get((i,first),""),alternative=altered.get((i,first),""),
                       ticks=sum(x["ticks"] for x in stages),births=stages[0]["births"],
                       breeders=stages[0]["breeders"],at2400=stages[0]["active"],
                       at4800=stages[1]["active"],at7200=stages[2]["active"])
            if t in (286,296):
                for p in csv_rows(scratch/"family.csv"):
                    if int(p["born"])>t:
                        break
                    if int(p["born"])==t and i in (int(p["a"]),int(p["b"])):
                        raise ValueError("payment after losing a rest action")
            results.append(entry)
            print(i,f,k,t,"finished",entry["ticks"],"ticks",flush=True)
        table(output/"controls.csv",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path,help="new output folder")
    cli.add_argument("--archive",type=Path,help="original launch.csv for direct row comparison")
    args=cli.parse_args()
    run(args.output,args.archive)
