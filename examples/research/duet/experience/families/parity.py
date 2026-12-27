"""Mask or reassign only the identity feature in disposable copies of the W32 host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r, analyze as screen
from examples.research.duet.experience.upkeep.analyze import require

SEEDS=[4240000029+10459*i for i in range(256)]
SIGNS=("native","zero","founders","shuffled")
DURATIONS=(0,2400)
HEADER=["identity",*r.HEADER]


def customize(cu,level,opening,alt):
    world=opening/"world.cpp"
    src=world.read_text()
    src=r.replace(world,src,"unsigned duration;","unsigned duration, identity_mode, identity_seed;")
    src=r.replace(world,src,"std::cin>>seed>>name>>gate::duration",
                  "std::cin>>seed>>gate::identity_mode>>name>>gate::duration")
    src=r.replace(world,src,"    auto z=create(seed,", """    gate::identity_seed=seed;
    if (gate::identity_mode>3) return 2;
    auto z=create(seed,""")
    world.write_text(src)
    src=cu.read_text()
    anchor="    features[13] = static_cast<std::int8_t>((ids[slot] & 1u) ? 16 : -16);"
    if not alt:
        src=r.replace(cu,src,anchor,anchor+"""
    const unsigned mode=gate::identity_mode;
    if (mode==1 || (mode==2 && ids[slot]>kInitialPopulation)) features[13]=0;
    if (mode==3) {
        const auto coin=counter_rng32({gate::identity_seed,1u},0x71d2e9u,(ids[slot]-1)/2,0,0);
        if (coin&1u) features[13]=-features[13];
    }""")
    else:
        # Keep the native feature and scores. Subtract the old contribution
        # and add the new one explicitly, from the two inherited alleles.
        src=r.replace(cu,src,anchor,anchor+"""
    const unsigned mode=gate::identity_mode;
    const auto pair=(ids[slot]+1)/2;
    const auto id_word=counter_rng4x32({gate::identity_seed,1u},0x71d2e9u,pair-1,0,0);
    const bool invert=(id_word.x^id_word.y^id_word.z^id_word.w)&1u;
    int target=0;
    if (mode==0 || (mode==2 && ids[slot]<257)) target=features[13];
    if (mode==3) target=((ids[slot]%2==1)!=invert) ? 16 : -16;""")
    anchor="        if (action == 5) score += gather_offset;"
    check="""        const auto* alleles=field<std::int8_t>(row,kPolicyAllelesOffset);
        const int address=13*kActions+action;
        const int inherited=(int(alleles[policy_allele_index(0,address,slot)])+
                             int(alleles[policy_allele_index(1,address,slot)]))/2;
        const auto packed=unsigned(policy[expressed_policy_index(action,3,slot)]);
        assert(std::int8_t((packed>>8)&255u)==inherited);
        assert(((packed>>16)&255u)==0);
"""
    if alt:
        check+="        score+=inherited*(target-int(features[13]));\n"
    src=r.replace(cu,src,anchor,check+anchor)
    cu.write_text(src)


def one(exe,seed,mode,work,untouched=False):
    for d in DURATIONS:
        key=[seed,"independent",d] if untouched else [seed,mode,"independent",d]
        path=work/"prefix"
        proc=subprocess.run([exe,path],input=" ".join(map(str,key))+"\n",text=True,capture_output=True)
        if proc.returncode:
            raise RuntimeError(f"{key} failed {proc.stderr[-400:]}")
        digest=sha256(path.read_bytes()).hexdigest()
        rows=[[digest,*v] for v in csv.reader(proc.stdout.splitlines())]
        screen.validate(seed,"independent",d,rows)
        for row in rows:
            yield [SIGNS[mode],*row]


def launch(path,jobs=1):
    if jobs<=0:
        raise ValueError("use positive worker count")
    path.mkdir(parents=True)
    t=time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        for name in ("panel","alternate","native"):
            folder=Path(work)/name
            folder.mkdir()
            ordinary=name=="native"
            exe=r.build(folder,"alt" if name=="alternate" else "main",
                        customize=None if ordinary else customize)
            seeds=SEEDS if name=="panel" else SEEDS[::32]
            def case(seed):
                with tempfile.TemporaryDirectory() as temp:
                    return [row for m in ((0,) if ordinary else range(4))
                            for row in one(exe,seed,m,Path(temp),ordinary)]
            with (path/(name+".csv")).open("x",newline="") as out:
                dst=csv.writer(out,lineterminator="\n")
                dst.writerow(HEADER)
                for i,rows in enumerate(pool.map(case,seeds),1):
                    dst.writerows(rows)
                    out.flush()
                    if i%4==0:
                        print(f"{name} {i}/{len(seeds)} in {time.monotonic()-t:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    args=cli.parse_args()
    launch(args.out,args.jobs)
