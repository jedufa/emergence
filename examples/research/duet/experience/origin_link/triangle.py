"""Second intervention implementation, using a private expression-only copy of each strand."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import run


def replace_region(src,start,end,new):
    run.require(src.count(start)==1 and src.count(end)==1,"intervention anchor count")
    a,b=src.index(start),src.index(end)
    run.require(a<b,"intervention anchor order")
    return src[:a]+new+src[b:]


def triangle(cu,level,opening,alt):
    run.customize(cu,level,opening,alt)
    path=opening.parent/"origin_link/stress.cpp"
    src=path.read_text()
    src=replace_region(src,'        if (mode=="cut")',"    }\n    void apply(",'''        assert(mode=="triangle" || mode=="direct");
        if (mode=="triangle") return i>2;
        return j==0 && i==2;
''')
    src=replace_region(src,"        const auto old=net.h;","    }\n    void birth(",'''        // Alter neither of the transmitted strands. Instead, zero the
        // unwanted weights in an expression-only copy before compiling.
        const auto old=net.edges.size();
        auto expression=z.genes[s];
        for (auto& strand:expression.copy) {
            for (int i=1;i<strand.size;++i) for (int j=0;j<i;++j)
                if (remove(j,i)) strand.bases[link(i,j)]=0;
        }
        net.express(expression,false);
        assert(old>=net.edges.size());
        affected+=old!=net.edges.size();
        removed+=int(old-net.edges.size());
        if (!newborn) z.record[s].replay(net,limit,net.h.data(),128);
''')
    src=replace_region(src,'        future(*z,source,chosen,field_seed,"intact");',
                       "    }\n    return std::cout.flush()","""        assert(chosen.a==0 && chosen.b==1 && chosen.c==2);
        future(*z,source,chosen,field_seed,"triangle");
        future(*z,source,chosen,field_seed,"direct",0,2);
""")
    path.write_text(src)


def simulate(path):
    path.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        exe=run.r.build(root,"alt",source=run.HERE/"stress.cpp",customize=triangle)
        with (path/"panel.csv").open("x",newline="") as out,(path/"counts.csv").open("x") as err:
            csv.writer(out,lineterminator="\n").writerow(run.HEADER)
            out.flush()
            print("i,j,k,source",file=err,flush=True)
            subprocess.run([exe,root/"prefix"],input="0 25\n",stdout=out,stderr=err,
                           check=True,text=True)
        (path/"prefix.sha256").write_text(sha256((root/"prefix").read_bytes()).hexdigest()+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    simulate(cli.parse_args().out)
