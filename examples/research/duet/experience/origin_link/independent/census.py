"""Small, directly readable active-graph censuses for independently rechecking predictors."""
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import io
import re
import sys
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link import cohort, forecast, motors, trace, validation
from examples.research.duet.experience.upkeep.run import require

# Sum of two physical alleles, each in [-3,3]. Preserve exact signed sums
# for sensors, all seven motor channels, and every forward connection.
ALPHABET = "fedcba0123456"
COLUMNS = ["seed","boundary","width","copies","expression"]
DIGESTS = ["seed","boundary","living","bytes","sha256"]


def keys(n):
    for i in range(n):
        yield ("input",i)
        for k in range(7):
            yield ("motor",i,k)
        for j in range(i):
            yield ("edge",i,j)


def pack(g,n):
    values = [g[k] for k in keys(n)]
    require(all(-6<=v<=6 for v in values),"expressed weight out of bounds")
    return "".join(ALPHABET[v+6] for v in values) or "."


def unpack(code,n):
    require(0<=n<=6 and bool(n)==(code!="."),"empty or overwidth circuit")
    letters = code if n else ""
    return dict(zip(keys(n),(ALPHABET.index(v)-6 for v in letters),strict=True))


def project(path):
    """Project a raw native frame. Also check every agent's clipped recurrence."""
    frame = zlib.decompress(path.read_bytes())
    population = trace.snapshot(frame)
    histogram = Counter()
    for pair,state,age,readings in population.values():
        require(len(readings)==min(6,age),"wrong age")
        g = trace.express([trace.Material(w,dict(zip(trace.layout(w),v,strict=True)),{}) for w,v in pair])
        require(trace.reconstruct(g,len(state),readings)==state,"hidden-state disagreement")
        histogram[len(state),pack(g,len(state))] += 1
    return histogram, (len(population),len(frame),sha256(frame).hexdigest())


def harvest(directory, seeds):
    expected = {f"{s}.{label}.z" for s in seeds for label in validation.LABELS}
    require(all(p.name in expected for p in directory.iterdir()),"unrecognized state file")
    waves, hashes = [], []
    for seed in seeds:
        for label in validation.LABELS:
            path = directory/f"{seed}.{label}.z"
            if not path.exists():
                continue
            histogram,digest = project(path)
            hashes.append([seed,label,*digest])
            for (n,code),count in sorted(histogram.items()):
                waves.append([seed,label,n,count,code])
    return audit.encode(COLUMNS,waves),audit.encode(DIGESTS,hashes)


def parse(data, digests):
    census = {}
    reader = csv.reader(io.StringIO(digests.decode(),newline=""))
    require(next(reader,None)==DIGESTS,"state digest header")
    for seed,label,live,size,sha in reader:
        key = int(seed), label
        require(key not in census and 0<int(live)<=512 and int(size)>trace.NATIVE_BYTES
                and re.fullmatch("[0-9a-f]{64}",sha),"state identity")
        census[key] = (int(live),{})
    reader = csv.reader(io.StringIO(data.decode(),newline=""))
    require(next(reader,None)==COLUMNS,"census header")
    for seed,label,width,count,code in reader:
        key = int(seed),label
        require(key in census,"graph lacks a frame")
        graphs = census[key][1]
        item = int(width),code
        require(item not in graphs and 0<int(count)<=512,"invalid or duplicate graph")
        graphs[item] = int(count)
    return census


def prediction(ref,frame):
    living = ref["active"]
    require(bool(living)==bool(frame),"missing or extra living census")
    if living:
        count, graphs = frame
        require(count==living==sum(graphs.values()),"census size")
    else:
        graphs = {}
    groups = [0]*3
    total = width = deep = 0
    for (n,code),number in graphs.items():
        g = unpack(code,n)
        labels = forecast.recursive(g,n)
        require(labels==motors.labels(g)-{3},"backward/forward disagreement")
        is_deep = cohort.deep(g,n)
        require(not labels or is_deep,"carrier without a long path")
        width += number*n
        deep += number*is_deep
        total += number*bool(labels)
        for i in labels:
            groups[i] += number
    require(width==ref["power"] and deep==ref["deep"],"width or structural reach")
    return dict(prior=groups[0],curvature=groups[1],two_step=groups[2],carriers=total,
                prevalence=Fraction(total,living) if living else None,
                pattern_flag=int(living>0 and 3*total>=living))
