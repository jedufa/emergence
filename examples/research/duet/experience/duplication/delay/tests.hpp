int selftest() {
    // All nine combinations of sensory and internal delays, two input laws.
    for (int law:{0,3}) for (int sensory=0;sensory<=2;++sensory)
        for (int internal=0;internal<=2;++internal) for (bool enabled:{false,true}) {
            extra::law=law;
            Pair g;
            g.reset(2);
            const int s=law ? rank(0) : input(0);
            g.copy[0].bases[s]=1;
            g.copy[1].bases[link(1,0)]=-1;
            g.copy[0].bases[motor(1,5)]=2;
            g.copy[1].bases[motor(1,0)]=-1;
            Clock genes;
            genes.side[0][s]=sensory;
            genes.side[1][link(1,0)]=internal;
            Circuit net;
            net.express(g,false);
            genes.install(g,net,enabled);
            assert(net.slots==sensory+internal);
            Trace t;
            const int horizon=2+(enabled ? sensory+internal : 0);
            Census c;
            c.add(net,horizon);
            assert(c.paths==1 && c.responsive==1);
            for (int a=1;a<=160;++a) {
                int x=a==1 ? 7 : a==130 ? -3 : 0;
                net.advance(law ? 0 : x,limit,law ? x : 0);
                t.push(law ? 0 : x,0,0,0,law ? x : 0);
                int v[6],score[kActions];
                replay(net,t,v);
                assert(v[0]==net.h[0] && v[1]==net.h[1]);
                int want=a==horizon ? -7 : a==129+horizon ? 3 : 0;
                assert(net.h[1]==want);
                net.scores(v,96,score);
                for (int k=0;k<kActions;++k)
                    assert(score[k]==sgn(want)*96*(k==5 ? 2 : k==0 ? -1 : 0));
                replay(net,t,v,horizon);
                assert(v[1]==(a>=horizon ? -x : 0));
                replay(net,t,v,0,true);
                assert(v[1]==(a==2 ? -7 : a==131 ? 3 : 0));
            }
            // Reuse a dirty slot with the same genome, no inherited experience.
            t.age=0;
            net.express(g,false);
            genes.install(g,net,enabled);
            for (int i=0;i<8;++i) {
                net.advance(0,limit,0);
                t.push(0);
                assert(!net.h[0] && !net.h[1]);
            }
        }
    extra::law=3;
    Pair g;
    g.reset(2);
    Clock genes;
    g.copy[0].bases[input(0)]=1;
    g.copy[1].bases[input(0)]=-1;
    genes.side[0][input(0)]=1;
    genes.side[1][input(0)]=2;
    assert(!genes.resolve(g,input(0)));
    g.copy[0].bases[input(0)]=2;
    assert(genes.resolve(g,input(0))==1);
    g.copy[1].bases[input(0)]=1;
    assert(genes.resolve(g,input(0))==2);
    Flow f;
    Timing child{};
    const uint2 key{91,17};
    for (int a:{0,1}) {
        auto donor=g.copy[a];
        donor.bases[link(1,0)]=1;
        genes.side[a][link(1,0)]=2;
        f.pass(child,genes.side[a],donor,donor,true,key,0,a);
        assert(child==genes.side[a]);
        auto shorter=donor;
        shorter.edit(1);
        shorter.bases[input(0)]=0;
        f.pass(child,genes.side[a],donor,shorter,false,key,1,a);
        assert(child==Timing{});
    }
    for (int d=0;d<=2;++d) {
        assert(Flow::step(d,true)==std::min(d+1,2));
        assert(Flow::step(d,false)==std::max(d-1,0));
    }
    long up=0,down=0;
    for (int i=0;i<8192;++i) {
        const auto& donor=g.copy[0];
        Timing source{};
        source[input(0)]=1;
        int site=f.pass(child,source,donor,donor,false,key,i,0);
        if (site<0) assert(child==source);
        else {
            assert(site==input(0));
            up+=child[site]==2;
            down+=child[site]==0;
        }
    }
    assert(up && down && up+down==f.edits);
    // A six-row chain at maximum per-link delay reaches exactly 18.
    g.reset(6);
    genes={};
    for (int i=0;i<6;++i) {
        int site=i ? link(i,i-1) : rank(i);
        g.copy[0].bases[site]=1;
        genes.side[0][site]=2;
    }
    g.copy[0].bases[motor(5,1)]=1;
    Circuit net;
    net.express(g,false);
    genes.install(g,net,true);
    Trace h;
    for (int a=1;a<=40;++a) {
        net.advance(0,limit,a==1 ? 1 : 0);
        h.push(0,0,0,0,a==1 ? 1 : 0);
        int check[6];
        replay(net,h,check);
        assert(check[5]==net.h[5] && check[5]==(a==18));
    }
    std::cout<<"passed impulses, slot counts, 18-step horizon, independent strands, mutation bounds, newborn reset and seven scores\n";
    return 0;
}
