// Alternate host check. Compute impulse responses from the inherited pair,
// without reading the first implementation's edge list or prefix coefficients.
    int classify(const Arena& z,int j) {
        const auto& g=z.genes[j];
        const int n=g.size();
        assert(n<=6);
        int impulse[6][6]{},flags=0;
        for (int i=0;i<n;++i) impulse[0][i]=sgn(g.get(input(i)));
        for (int lag=1;lag<6;++lag)
            for (int i=0;i<n;++i)
                for (int p=0;p<i;++p)
                    impulse[lag][i]+=impulse[lag-1][p]*g.edge(i,p,false);
        for (int i=0;i<n;++i) {
            const int v=sgn(g.get(motor(i,0))-g.get(motor(i,5)));
            std::array<int,6> k;
            for (int lag=0;lag<6;++lag) k[lag]=impulse[lag][i]*v;
            if (k==std::array<int,6>{0,-1,1}) labels[j][i]=1;
            else if (k==std::array<int,6>{1,-2,1}) labels[j][i]=2;
            else if (k==std::array<int,6>{-1,0,1}) labels[j][i]=4;
            else labels[j][i]=8;
            flags|=labels[j][i];
        }
        return flags;
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        classify(z,j);
    }

    void combine(const Arena& z,int j,int* dest,ReadingCounts& stats) const {
        const auto& g=z.genes[j];
        const auto& h=z.record[j];
        if (!selected || h.age<3) return;
        const int n=g.size();
        if (std::find(labels[j],labels[j]+n,selected)==labels[j]+n) return;
        ++exposed;
        // Evolve the alternative using the genome directly. The graph is
        // triangular and has forgotten every input older than its width.
        int prev[6]{},next[6]{};
        for (int lag=std::min(n,h.age);lag>=1;--lag) {
            int x=h.back(lag);
            if (selected==1 && lag==2) x=h.back(1);
            if (selected==4 && lag==1) x=h.back(2);
            for (int i=0;i<n;++i) {
                int s=x*sgn(g.get(input(i)));
                for (int p=0;p<i;++p) s+=g.edge(i,p,false)*prev[p];
                next[i]=std::clamp(s,-1023,1023);
            }
            std::copy_n(next,n,prev);
        }
        // Add only the differences from the targeted votes. Never call
        // Trace::replay or Circuit::scores for this intervention.
        bool changed=false;
        for (int a=0;a<kActions;++a) {
            int delta=0;
            for (int i=0;i<n;++i) if (labels[j][i]==selected)
                delta+=(sgn(prev[i])-sgn(z.net[j].h[i]))*g.get(motor(i,a));
            dest[a]+=z.env.gain*delta;
            changed|=delta!=0;
        }
        stats.altered+=changed;
    }
