"""Check every birth summary and replay the planned paired comparisons."""
import argparse
import csv
from pathlib import Path
import re
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import run as r
from examples.research.duet.experience.opening import analyze as opening
from examples.research.duet.experience.upkeep import analyze as a

require = a.require
PAIRS = (("whole","founder"),("mix","whole"),("full","linked"),
         ("full","mix"),("native","mix"),("memory","mix"),
         ("full","native"),("full","memory"),("full","late"),("full","early"))
SUPPLEMENT = (("policy","mix"),("trait","mix"),("native","policy"),("native","trait"))
OUTCOMES = ("closed_two","alive4800")


def modes(arm, part):
    require(arm in r.ALL and part in (1,2), "bad rule")
    active = arm in ("full","linked") or (arm=="early" and part==1) or (arm=="late" and part==2)
    return (arm in ("whole","linked","founder","mirror"),
            active or arm in ("native","policy","trait"), active or arm=="memory")


def check_window(arm, part, v):
    whole,native,extra = modes(arm,part)
    b = v["births"]
    start,end = v["start"], v["start"]+v["ticks"]
    require(min(v[k] for k in r.OBS)>=0,"negative assembly measurement")
    for first,count in (("first_rest","resting"),("first_two","rest_two"),("first_closed","closed_two")):
        require(bool(v[first])==bool(v[count]) and (not v[first] or start<v[first]<=end), "birth time")
    require(v["closed_two"]<=v["rest_two"]<=v["resting"]<=b and
            (not v["first_two"] or v["first_rest"]<=v["first_two"]) and
            v["rest_novel"]<=v["resting"] and v["novel"]<=b, "rest counts")
    if part==1:
        require(not v["closed_two"] and v["rest_two"]<=v["two"] and
                (not v["first_two"] or v["first_grand"]<=v["first_two"]) and
                (not v["first_rest"] or v["first_birth"]<=v["first_rest"]), "opening parents")
    else:
        require(v["rest_two"]==b and v["first_two"]==v["first_rest"] and
                (not v["closed_two"] or (v["first_closed"]>v["first_rest"] and v["breeders"]>=2)) and
                (not v["active"] or v["closed_two"]), "closed parents")
    require(v["policy_hits"]<=224*b and v["trait_hits"]<=32*b and
            (native or not (v["policy_hits"]+v["trait_hits"])), "native mutation")
    require((arm!="policy" or not v["trait_hits"]) and (arm!="trait" or not v["policy_hits"]),
            "wrong edit address")
    require(v["mosaic"]<=2*b and (not whole or not v["mosaic"]), "whole-copy constraint")
    require(arm not in ("founder","mirror") or not (v["novel"]+v["rest_novel"]), "policy not a founder")
    require(extra or not any(v[k] for k in ("additions","deletions","up_attempts",
                                            "down_attempts","point_changes")), "extra mutation")
    if not extra and arm!="early":
        require(not any(v[k] for k in ("first_unit","power","copied","exposure","paid"))
                and v["zero_width"]==v["active"], "nonempty controller")


def validate(seed,arm,rows):
    require(len(rows)==2 and all(len(row)==len(r.HEADER) and row[0]==arm for row in rows),
            "arm or row length")
    projected = [row[-len(r.screen.HEADER):] for row in rows]
    s = opening.validate(seed,"independent",2400,projected)
    parts = []
    for i,row in enumerate(rows,1):
        v = dict(zip(r.HEADER,row,strict=True))
        require(re.fullmatch("[0-9a-f]{64}",v["state"]), "missing state")
        for field in r.HEADER:
            if field not in ("rule","arm","phase","state","prefix"):
                v[field] = int(v[field])
        check_window(arm,i,v)
        parts.append(v)
    x,y = parts
    if not x["active"]:
        require(x["state"]==y["state"],"dead state changed")
    return dict(seed=seed, rule=arm, first_birth=x["first_birth"], first_gathers=x["first_gathers"],
                first_rest=x["first_rest"], first_two=x["first_two"], rest_two=x["rest_two"],
                resting=x["resting"], mixed=x["mixed"], gathering=x["gathering"],
                births=x["births"], alive2400=x["active"], first_ordinary=y["first_rest"],
                first_closed=y["first_closed"], closed_two=y["closed_two"], alive4800=y["active"],
                later_births=y["births"], later_breeders=y["breeders"],
                policy_hits=x["policy_hits"]+y["policy_hits"], trait_hits=x["trait_hits"]+y["trait_hits"],
                additions=x["additions"]+y["additions"], deletions=x["deletions"]+y["deletions"],
                point_changes=x["point_changes"]+y["point_changes"], mosaic=x["mosaic"]+y["mosaic"],
                novel=x["novel"]+y["novel"], opening_rest_novel=x["rest_novel"],
                later_rest_novel=y["rest_novel"], elapsed=s["elapsed"], decisions=s["decisions"],
                paid=s["paid"])


def check_matched(rows):
    for x,y in (("early","full"),("late","mix")):
        require(rows[x][0][1:]==rows[y][0][1:],"different at closure")
    # These first actions and founder opportunities occur before any
    # inheritance or mutation can change later behavior.
    first = r.HEADER.index("rich")
    last = r.HEADER.index("first_gathers")+1
    require(len({tuple(w[0][first:last]) for w in rows.values()})==1,"first birth changed")


def read(path,seeds=r.SEEDS,arms=r.ARMS):
    cases,controls = {},[]
    with Path(path).open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==r.HEADER,"panel header")
        for seed in seeds:
            raw = {}
            for arm in arms:
                rows = [next(reader,[]) for _ in range(2)]
                cases[seed,arm] = validate(seed,arm,rows)
                raw[arm] = rows
                if seed in r.CHECKS or seed in r.OLD:
                    controls.extend(rows)
            if tuple(arms)==r.ARMS:
                check_matched(raw)
        require(next(reader,None) is None,"trailing row")
    return cases,controls


def totals(cases,arms=r.ALL):
    for name in arms:
        group = [v for (k,arm),v in cases.items() if arm==name]
        def count(key):
            return sum(v[key]>0 for v in group)
        nkeys = ("first_birth","first_rest","first_two","alive2400","later_births",
                 "later_breeders","closed_two","alive4800")
        keys = ("resting","mixed","gathering","births","rest_two","later_births",
                "later_breeders","closed_two","mosaic","novel","opening_rest_novel",
                "later_rest_novel","policy_hits","trait_hits","additions","deletions",
                "point_changes","elapsed","decisions","paid")
        yield dict(rule=name,n=len(group),**{k:count(k) for k in nkeys},
                   **{"total_"+k:sum(v[k] for v in group) for k in keys})


def by_opening(cases):
    for name in r.ALL:
        group = [v for (k,arm),v in cases.items() if arm==name]
        for label in ("no_birth","no_rest_pair","founder_involved_only","two_nonfounders"):
            def classify(v):
                if not v["births"]:
                    return "no_birth"
                if not v["resting"]:
                    return "no_rest_pair"
                return "two_nonfounders" if v["rest_two"] else "founder_involved_only"
            subset = [v for v in group if classify(v)==label]
            yield dict(rule=name,opening=label,n=len(subset),
                       **{k:sum(v[k]>0 for v in subset) for k in
                          ("alive2400","later_births","later_breeders","closed_two","alive4800")})


def effects(cases,seeds=r.SEEDS,pairs=PAIRS):
    for first,second in pairs:
        for endpoint in OUTCOMES:
            flags = [[int(cases[s,arm][endpoint]>0) for s in seeds] for arm in (first,second)]
            diffs = [x-y for x,y in zip(*flags)]
            result = a.exact(diffs)
            result["adjusted"] = min(1,len(pairs)*len(OUTCOMES)*result["p"])
            yield dict(first=first,second=second,endpoint=endpoint,
                       first_count=sum(flags[0]),second_count=sum(flags[1]),**result,
                       passed=int(result["adjusted"]<0.05 and sum(diffs)>0))


def chance(cases,seeds=r.SEEDS):
    for outcome in ("first_rest","first_two","alive2400",*OUTCOMES):
        values=[(bool(cases[s,"founder"][outcome]),bool(cases[s,"mirror"][outcome])) for s in seeds]
        yield dict(outcome=outcome,both=values.count((True,True)),founder_only=values.count((True,False)),
                   mirror_only=values.count((False,True)),neither=values.count((False,False)))


def analyze(root,out):
    _,prior = read(root/"prior.csv",r.OLD,("full",))
    r.compare_prior(prior)
    cases,controls = read(root/"panel.csv")
    extra,other = read(root/"components.csv",r.SEEDS,r.COMPONENTS)
    cases.update(extra)
    for seed in r.SEEDS:
        require(len({(v["first_birth"],v["first_gathers"])
                     for v in (cases[seed,arm] for arm in r.ALL)})==1,"supplementary founder mismatch")
    expected = []
    for i in range(len(r.CHECKS)):
        for comparison,rules in ((controls,r.ARMS),(other,r.COMPONENTS)):
            n = len(rules)*2
            expected.extend(comparison[i*n:(i+1)*n])
    out.mkdir(parents=True)
    a.write(out/"origins.csv",cases.values())
    a.write(out/"totals.csv",totals(cases))
    a.write(out/"effects.csv",effects(cases))
    a.write(out/"opening.csv",by_opening(cases))
    a.write(out/"components.csv",effects(cases,pairs=SUPPLEMENT))
    a.write(out/"chance.csv",chance(cases))
    return expected


def verify(root):
    root=Path(root)
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"tables"
        controls=analyze(root,out)
        for f in out.iterdir():
            require(f.read_bytes()==(root/"res"/f.name).read_bytes(),"changed "+f.name)
        with (root/"alt.csv").open(newline="") as src:
            require(list(csv.reader(src))==[r.HEADER,*controls],"different alternate run")
    print("Verified 256 matched starts, 3,072 histories, 20 + 8 contrasts, 16 prior and 96 alternate runs.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        analyze(args.root,args.root/"res")
