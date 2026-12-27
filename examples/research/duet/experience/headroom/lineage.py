"""Check a preselected high-response history and attribute its private decisions."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import analyze as a, run, truth

AGENT = "uid age history action depth strand0 tags0 strand1 tags1".split()+[f"base{i}" for i in range(7)]
MODES = ("full", "without_tags", "only_tags")
LENGTHS = {n*(n+9):n for n in range(13)}
require = run.require


def select(data):
    return max(run.SEEDS, key=lambda s:a.source(data[s,"move"])["response"]), "move"


def read_strand(raw, marks, uid, birth):
    require(len(raw) in LENGTHS and all(v in "0123456" for v in raw), "invalid strand")
    n = LENGTHS[len(raw)]
    strand = [int(x)-3 for x in raw]
    tags = {}
    if marks:
        for record in marks.split("/"):
            src,dst,child,when,side = map(int, record.split(":"))
            index = dst*(dst+9)+9+2*src
            require(0<=src<dst<n and 256<child<=uid and 1<=when<=birth and side in (0,1)
                    and (when==birth)==(child==uid) and index not in tags and strand[index]==1,
                    "invalid inherited link tag")
            tags[index] = (child,when,side,src,dst)
    return strand,tags


def sign(x):
    return (x>0)-(x<0)


def express(copies, mode):
    """Apply allele removal before summing and reducing each diploid link to its sign."""
    def value(index, edge=False):
        return sum(strand[index] for strand,tags in copies if index<len(strand)
                   and (not edge or mode=="full" or (index in tags)==(mode=="only_tags")))

    n = max(LENGTHS[len(s)] for s,_ in copies)
    rows, depths = [], []
    longest = 0
    for i in range(n):
        offset = i*(i+9)
        sensor = sign(value(offset))
        motor = [value(offset+2+k) for k in range(7)]
        edges = [(j,sign(value(offset+9+2*j,True))) for j in range(i)]
        edges = [(j,v) for j,v in edges if v]
        depth = max([abs(sensor), *[depths[j]+1 for j,_ in edges if depths[j]]])
        depths.append(depth)
        if len(set(motor))>1:
            longest = max(longest,depth)
        rows.append((sensor,edges,motor))
    return rows,longest


def unpack(r):
    uid,age,history,action,depth = [int(r[k]) for k in AGENT[:5]]
    require(0<=age<=57600 and 0<=history<(1<<min(12,age)) and 0<=action<7, "invalid age or history")
    copies = [read_strand(r[f"strand{i}"], r[f"tags{i}"], uid, 57600-age) for i in (0,1)]
    base = [int(r[f"base{k}"]) for k in range(7)]
    require(base[0]==0 and max(abs(v) for v in base)<=524288, "invalid native scores")
    return uid,age,history,action,depth,copies,base


def reduce_case(t, folder, out, raw=None):
    """Double-check the C++ tables by reconstructing all choices from saved alleles."""
    size = t["source",24]
    total = a.source(t)
    seen, tags, by_agent = set(), Counter(), Counter()
    population, modes, ages, records = Counter(), {m:Counter() for m in MODES}, {}, []
    population.update(active=size["active"], born=total["births"], moves=total["moved"],
                      eligible=0, marked_agents=0, marked_copies=0, other_forward=0,
                      power=0, wide=0, deep=0)
    for m in MODES:
        modes[m].update(deep=0, changed=0, changed_factual=0, changed_agents=0)
        for k in range(1,13):
            ages[m,k] = [0]*7
    with (folder/"agents.csv").open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==AGENT, "agent columns")
        for record in reader:
            r = dict(zip(AGENT, record, strict=True))
            uid,age,history,action,depth,copies,base = unpack(r)
            require(uid not in seen and 1<=uid<=256+total["births"], "invalid UID")
            seen.add(uid)
            full, d = express(copies,"full")
            require(d==depth, "different expressed depth")
            population["power"] += len(full)
            population["wide"] += len(full)>=7
            population["deep"] += d>=7
            if age<12:
                continue
            population["eligible"] += 1
            inherited = set()
            for strand, marked in copies:
                tags.update(marked.values())
                inherited.update(marked.values())
                population["marked_copies"] += len(marked)
                population["other_forward"] += sum(
                    bool(strand[i*(i+9)+9+2*j]) for i in range(LENGTHS[len(strand)]) for j in range(i)
                ) - len(marked)
            by_agent.update(inherited)
            population["marked_agents"] += bool(inherited)
            original = None
            for m in MODES:
                rows, new_depth = (full,d) if m=="full" else express(copies,m)
                table = truth.winner_table(rows, base)
                if raw:
                    require(raw.read(4096)==table, "native actions differ from reconstructed choices")
                records.append(dict(uid=uid, mode=m, sha256=sha256(table).hexdigest()))
                if m=="full":
                    require(table[history]==action, "factual action")
                    original = table
                modes[m]["deep"] += new_depth>=7
                modes[m]["changed_agents"] += table!=original
                modes[m]["changed_factual"] += table[history]!=action
                modes[m]["changed"] += sum(x!=y for x,y in zip(table,original,strict=True))
                for k, effects in enumerate(truth.responses(table,history), 1):
                    require(k<=new_depth or not any(effects), "unreachable choice change")
                    for i,count in enumerate(effects):
                        ages[m,k][i] += count
                    ages[m,k][6] += int(effects[0]>0)

    require(len(seen)==size["active"] and all(population[k]==size[k] for k in ("power","wide","deep")),
            "pre-shock census differs")
    if raw:
        require(not raw.read(1), "trailing native decisions")
    population["distinct_tags"] = len(tags)
    require(len(tags)<=total["moved"] and population["marked_copies"]==sum(tags.values()), "tag counts")
    exposed = population["eligible"]
    out.mkdir(parents=True,exist_ok=True)
    a.write(out/"population.csv", [dict(population)])
    a.write(out/"removal.csv", [dict(mode=m, eligible=exposed, cases=4096*exposed, **counts)
                                 for m,counts in modes.items()])
    a.write(out/"ages.csv", [
        dict(mode=m, lag=k, agents=exposed, pairs=exposed*2048, different=d, favors=f, avoids=b,
             response=a.ratio(f-b,exposed*2048), factual_changed=cd, factual_favors=cf, factual_avoids=cb,
             factual_response=a.ratio(cf-cb,exposed), responsive=reactive)
        for (m,k),(d,f,b,cd,cf,cb,reactive) in ages.items()])
    with (out/"tags.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow("child tick side source destination copies agents".split())
        for tag in sorted(tags):
            writer.writerow([*tag,tags[tag],by_agent[tag]])
    with (out/"tables.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["uid","mode","sha256"],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def check_path(data, key, folder):
    t = a.read(folder/"panel.csv", [key], True)[key]
    require(t=={k:v for k,v in data[key].items() if k[0] in ("source","hard")},
            "tagging changed the history")
    return t


def verify(root):
    data = a.read(root/"panel.csv")
    key = select(data)
    folder = root/"lineage"
    t = check_path(data,key,folder)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        reduce_case(t,folder,out)
        for name,digest in a.manifest(out).items():
            require(sha256((folder/name).read_bytes()).hexdigest()==digest, "changed lineage file "+name)
    return key


def simulate(root):
    data = a.read(root/"panel.csv")
    key = select(data)
    folder = root/"lineage"
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"lineage"
        raw = Path(work)/"choices"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-O3", HERE/"lineage.cpp", "-o", exe],check=True)
        result = subprocess.run([exe, folder/"agents.csv", raw], input=f"{key[0]}\n".encode(),
                                stdout=subprocess.PIPE,check=True)
        (folder/"panel.csv").write_bytes((",".join(run.HEADER)+"\n").encode()+result.stdout)
        t = check_path(data,key,folder)
        print("Reproduced 28 intact windows for", key, flush=True)
        with raw.open("rb") as f:
            reduce_case(t,folder,folder,f)
    return key


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    print("Verified", verify(args.root) if args.check else simulate(args.root))
