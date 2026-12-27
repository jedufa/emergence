"""Validate all windows, including early stops, and compare complete paired origins."""
from fractions import Fraction
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.origin_link.independent.verify import CARRY
from examples.research.duet.experience.origin_link.no_new import run
from examples.research.duet.experience.upkeep.analyze import exact, require

HEADER, config = run.HEADER, follow.config
# The older accounting routine permits an extra restricted arm called blind.
# Use that spelling only during its validation of the fourth-reading arm.
SPEC = [("blind" if p=="fourth" else p,i) for p,i in run.SPEC]
IGNORED = long_analysis.AUDITS | {"eligible_age","unequal_readings"}
TOTALS = ("ticks","decisions","births","paid",*run.MUTATION,
          "checked_copies","eligible_age","unequal_readings","altered")
PRIMARY = (("frozen","third"),("fourth","third"))


def restore(reader):
    """Inactive windows retain the final clock and cumulative values for their own branch."""
    fields, rows = {}, []
    for phase,part in run.SPEC:
        prior = fields.get((phase,part-1)) if part>1 or phase=="source" else fields["source",24]
        if prior is None or int(prior["active"]):
            raw = next(reader,None)
            require(raw is not None and len(raw)==len(HEADER),"missing active observation")
            v = dict(zip(HEADER,raw))
            require(int(v["ticks"])>0,"empty interval in active observations")
        else:
            v = dict.fromkeys(HEADER,"0")
            v.update({k:prior[k] for k in CARRY})
            v.update(start=str(int(prior["start"])+int(prior["ticks"])), phase=phase, part=str(part))
        require((v["phase"],v["part"])==(phase,str(part)),"wrong interval")
        fields[phase,part] = v
        rows.append(list(v.values()))
    return rows


def validate(seed,rows):
    pos = HEADER.index("phase")
    require(len(rows)==len(run.SPEC) and all(len(r)==len(HEADER) and r[pos]==p
            for r,(p,i) in zip(rows,run.SPEC)),"phase mismatch")
    alias = [r[:pos]+[p]+r[pos+1:] for r,(p,i) in zip(rows,SPEC)]
    checked = long_analysis.validate(seed,run.ARM,alias,study=sys.modules[__name__],spec=SPEC)
    t = {original:checked[q] for original,q in zip(run.SPEC,SPEC)}
    for (phase,_),v in t.items():
        frozen = phase in run.FROZEN
        require(v["checked_copies"]==2*v["births"]*frozen,"inherited strands not accounted for")
        require(v["native_mutations"]<=256*v["births"] and
                (not frozen or not any(v[k] for k in run.MUTATION)),"unexpected mutation")
        require(v["altered"]<=v["unequal_readings"]<=v["eligible_age"]<=v["decisions"] and
                (phase in ("third","fourth") or not v["eligible_age"]),"replacement exposure")
        if phase in ("third","fourth"):
            age = 3 if phase=="third" else 4
            require(age*v["eligible_age"]<=v["exposure"],"insufficient width for replacement")
    return t


def branch(seed,t,phase):
    n = 24 if phase=="source" else 4
    rows = [t[phase,i] for i in range(1,n+1)]
    different = changed = 0
    if phase in ("third","fourth"):
        for i,v in enumerate(rows,1):
            changed += v["altered"]
            frozen = t["frozen",i]
            if not different and any(frozen[k]!=v[k] for k in v if k not in IGNORED):
                require(changed,"divergence before any score changed")
                different = i
    return dict(seed=seed,phase=phase,entered=256 if phase=="source" else t["source",24]["active"],
                end=rows[-1]["active"],deep_end=rows[-1]["deep"],first_different=different,
                **{k:sum(v[k] for v in rows) for k in TOTALS})


def origin(seed,t,prefix,branches):
    first,second,entry = (t["source",i] for i in (1,2,24))
    return dict(seed=seed,prefix=prefix,first_birth=first["first_birth"],first_unit=entry["first_unit"],
                first_deep=entry["first_deep"],at2400=first["active"],at4800=second["active"],
                rest_second=second["resting"],at57600=entry["active"],deep_entry=entry["deep"],
                **{p:branches[p]["end"] for p in run.PHASES[1:]},
                **{p+"_altered":branches[p]["altered"] for p in ("third","fourth")},
                **{k:branches["source"][k]+branches["hard"][k]
                   for k in ("births","ticks","decisions","paid")})


def aggregate(branches):
    for phase in run.PHASES:
        group = [v for v in branches if v["phase"]==phase]
        yield dict(phase=phase,n=len(group),
                   **{"worlds_"+k:sum(v[k]>0 for v in group)
                      for k in ("entered","end","births","eligible_age","unequal_readings","altered",
                                "first_different")},
                   **{k:sum(v[k] for v in group) for k in TOTALS})


def contrast(cases,first,second):
    pairs = [(bool(v[first]),bool(v[second])) for v in cases]
    wins,losses = pairs.count((True,False)),pairs.count((False,True))
    both,neither = pairs.count((True,True)),pairs.count((False,False))
    return dict(first=first,second=second,both=both,neither=neither,wins=wins,losses=losses,
                ties=both+neither,difference=Fraction(wins-losses,len(pairs)))


def test(cases,first,second):
    require((first,second) in PRIMARY,"unregistered contrast")
    cells = contrast(cases,first,second)
    n = cells["wins"]+cells["losses"]
    delta = abs(cells["wins"]-cells["losses"])
    tail = sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=delta)
    p = Fraction(tail,2**n)
    ref = exact([int(bool(v[first]))-int(bool(v[second])) for v in cases])
    require(all(ref[k]==cells[k] for k in ("wins","losses","ties")) and ref["p"]==float(p),
            "sign tests disagree")
    return dict(**cells,p=p,adjusted=min(1,2*p),passed=int(cells["difference"]>0 and 2*p<Fraction(1,20)))
