int period=0;
long changed_actions=0,gather_rest=0,different_readings=0;

void census(const Arena& z,unsigned seed,const std::string& path) {
    std::ofstream out(path+".paths");
    assert(out);
    out<<"seed,period,active,wide,heard,reachable,impulse,pure,different_readings,changed_actions,gather_rest\n";
    int active=0,wide=0,heard=0,reachable=0,impulse=0,pure=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        ++active;
        const auto& net=z.net[j];
        const int n=net.size();
        assert(n<=6);
        wide+=n>=period;
        bool can=false,exists=false,alone=false,sense=false;
        int order[6]{},acc[6]{},observed[6]{},tmp[6]{},h[6]{},e[6]{};
        for (int i=0;i<n;++i) {
            acc[i]=net.units[i].extra_sense;
            order[i]=acc[i]!=0;
            sense|=order[i]!=0;
        }
        // Each earlier row receives only previous states. A unit pulse
        // stays well below the clipping limit with at most six rows.
        for (int d=1;d<=n;++d) {
            net.apply(observed,tmp,0,limit,int(d==1));
            std::copy_n(tmp,n,observed);
            net.apply(e,tmp,int(d==1),limit,0);
            std::copy_n(tmp,n,e);
            int next[6]{},links[6]{};
            for (int i=0;i<n;++i) {
                const auto& u=net.units[i];
                assert(observed[i]==acc[i]);
                bool motor=false;
                for (int k=1;k<kActions;++k) motor|=u.out[k]!=u.out[0];
                if (d==period && motor) {
                    can|=order[i]!=0;
                    exists|=acc[i]!=0;
                }
                if (e[i] || (d!=period && acc[i])) h[i]|=1;
                if (d==period && motor && acc[i]) h[i]|=2;
                for (int m=u.begin;m<u.end;++m) {
                    const auto& edge=net.edges[m];
                    next[i]+=acc[edge.from]*edge.weight;
                    links[i]|=order[edge.from];
                }
            }
            std::copy_n(next,n,acc);
            std::copy_n(links,n,order);
        }
        for (int i=0;i<n;++i) alone|=h[i]==2;
        heard+=sense;
        reachable+=can;
        impulse+=exists;
        pure+=alone;
    }
    out<<seed<<','<<period<<','<<active<<','<<wide<<','<<heard<<','<<reachable<<','
       <<impulse<<','<<pure<<','<<different_readings<<','<<changed_actions<<','<<gather_rest<<'\n';
    out.close();
    assert(out);
}
