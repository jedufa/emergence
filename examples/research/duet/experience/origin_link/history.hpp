// Inserted into the isolated long-trajectory host before the observer sees a birth.
namespace withdrawn {
struct Edit {
    unsigned step,uid,side,parent,site;
    int sign;
};
constexpr Edit events[]={
    {22551,63306,0,62338,0,-1},
    {34502,98476,1,98385,24,1},
    {35370,101180,0,100497,33,1},
    {40203,116174,0,115479,19,-1},
    {44180,128238,1,128098,31,1},
    {44180,128238,1,128098,5,-1}
};

static int mode,hits;

void intervene(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
    for (int k=0;k<6;++k) {
        const auto& item=events[k];
        if ((mode!=k+1 && !(mode==7 && k>=4)) || item.uid!=e.agent_id) continue;
        assert(e.absolute_tick+1==item.step && z.w.header()[kNextAbsoluteTick]==item.step);
        const auto p=item.side ? e.parent_b_id : e.parent_a_id;
        const int parent=z.by_id.at(p);
        assert(p==item.parent && z.w.ids()[parent]==p && z.w.alive(parent));
        const int h=(counter_rng32(key,0x71cf02u,item.uid,0,0)>>item.side)&1u;
        assert(h==1);
        auto& changed=z.genes[j].copy[item.side].bases.at(item.site);
        const auto before=z.genes[parent].copy[h].bases.at(item.site);
        assert(before==0 && changed==item.sign);
        const auto index=[&] {
            for (int i=0;i<90;++i) if (unsigned(legacy(i))==item.site) return i;
            return -1;
        }();
        assert(index>=0);
        const auto v=counter_rng4x32(key,0x71cf03u,item.uid,item.side,index/4);
        const unsigned draws[]={v.x,v.y,v.z,v.w};
        const auto word=draws[index%4];
        assert((word&1023u)<8 && (word&1024u ? 1 : -1)==item.sign);
#ifdef COPY_PARENT_ALLELE
        changed=before;
#else
        changed=0;
#endif
        z.net[j].express(z.genes[j],false);
        ++hits;
    }
}

void count(const Arena& z) {
    int detector=0,aligned=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& g=z.genes[j];
        const int s=sgn(g.get(input(0)));
        const int x=g.edge(1,0,false), y=g.edge(2,1,false);
        const int q=x*y*s;
        if (!q || g.get(input(1)) || g.get(input(2)) || g.edge(2,0,false)!=-x*y) continue;
        ++detector;
        aligned+=q*(g.get(motor(2,0))-g.get(motor(2,5)))>0;
        const auto& h=z.record[j];
        const int b=h.age>=2 ? std::min(h.back(2),limit) : 0;
        const int c=h.age>=3 ? std::min(h.back(3),limit) : 0;
        assert(z.net[j].h.at(2)==q*(c-b));
    }
    std::cout<<mode<<','<<hits<<','<<detector<<','<<aligned<<',';
}
}
