// Included inside Assembly in the disposable directional-probe build.
static constexpr int keep_sites[8]={0,10,19,22,31,33,24,29};
struct Response {
    long total{},equal{},gain{},loss{},other{};
    void add(int plus,int minus) {
        ++total;
        if (plus==minus) ++equal;
        else if (plus==5) ++gain;
        else if (minus==5) ++loss;
        else ++other;
        assert(total==equal+gain+loss+other);
    }
    void emit(std::ostream& out) const {
        out<<','<<total<<','<<equal<<','<<gain<<','<<loss<<','<<other<<'\n';
    }
};
Response phase[2][2][2]{},subset[256]{};
int first_g[256]{},first_b[256]{};
int onset=0;
std::uint64_t pioneer=0;
std::ofstream contexts;
std::string prefix_path;

void orientation(Arena& z,int j,uint2 key,const std::uint8_t* sites,
                 int good,int bad,int live_g,int live_b,int edit_g,int edit_b,
                 const int* real,const int* raw) {
    if (good<0) return;
    const auto decision=z.w.header()[kNextAbsoluteTick]+1;
    const auto& g=z.genes[j];
    const int a=sgn(g.get(input(0))),b=sgn(g.get(input(1))),c=g.edge(1,0,false);
    const int d=sgn(g.get(input(2))),e=g.edge(2,0,false),f=g.edge(2,1,false);
    const bool dd=d==-1 && a*e+b*f==2 && a*c*f==-1;
    const bool muted=edit_g==edit_b;
    phase[decision>=49083][dd][muted].add(live_g,live_b);
    if (!onset && muted && live_g==5 && live_b!=5) {
        onset=int(decision);
        pioneer=z.w.ids()[j];
    }
    if (z.w.ids()[j]!=144429) return;
    const auto& history=z.record[j];
    assert(dd && !(memory::mask & kRandomTies) && marked[j]==1);
    int base[kActions];
    const int executed=assembly_native_scores(sites,j,memory::mask,key,0,real,base);
    assert(executed==controller_action(sites,j,memory::mask,key,0,real));
    for (int k=0;k<kActions;++k) base[k]-=raw[k];
    contexts<<decision<<','<<good<<','<<bad<<','<<executed;
    strand(contexts,g.copy[0]);
    strand(contexts,g.copy[1]);
    int readings[6];
    for (int i=0;i<std::min(6,history.age);++i) readings[i]=history.back(i+1);
    values(contexts,readings,std::min(6,history.age));
    values(contexts,base,kActions);
    contexts<<'\n';
    for (int mask=0;mask<256;++mask) {
        Pair alt=g;
        for (int k=0;k<8;++k) if (!(mask & (1<<k))) {
            const int pos=keep_sites[k];
            for (auto& side:alt.copy) if (pos<length(side.size)) side.bases[pos]=0;
        }
        Circuit net;
        net.express(alt,false);
        auto action=[&](int prior) {
            int v[128],score[kActions];
            history.replay(net,limit,v,128,3,prior);
            net.scores(v,z.env.gain,score);
            for (int k=0;k<kActions;++k) score[k]+=real[k]-raw[k];
            return controller_action(sites,j,memory::mask,key,0,score);
        };
        const int positive=action(good),negative=action(bad);
        if (mask==255) assert(positive==live_g && negative==live_b);
        if (mask==(255-16)) assert(positive==edit_g && negative==edit_b);
        if (decision==49083) { first_g[mask]=positive; first_b[mask]=negative; }
        subset[mask].add(positive,negative);
    }
}

void write_orientation() {
    contexts.flush();
    assert(contexts && onset && subset[255].total);
    std::ofstream out(prefix_path+".directions.csv"),msc(prefix_path+".masks.csv");
    out<<"first_tick,first_agent,from_49083,second_difference,cleared_same,"
          "eligible,same,gather_good_only,gather_bad_only,other_split\n";
    for (int i:{0,1}) for (int j:{0,1}) for (int k:{0,1}) {
        out<<onset<<','<<pioneer<<','<<i<<','<<j<<','<<k;
        phase[i][j][k].emit(out);
    }
    msc<<"mask,at_49083_good,at_49083_bad,eligible,same,gather_good_only,gather_bad_only,other_split\n";
    for (int mask=0;mask<256;++mask) {
        msc<<mask<<','<<first_g[mask]<<','<<first_b[mask];
        subset[mask].emit(msc);
    }
    out.flush(); msc.flush();
    assert(out && msc);
}
