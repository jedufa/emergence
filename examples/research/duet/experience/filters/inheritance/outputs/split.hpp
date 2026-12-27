// Final readout only. The reproductive state and its real memory never change here.
struct Partition : NoNew {
    // 0 intact (no hook), 1 all substitutions, 2 named only, 3 complement only.
    int mode{};
    long eligible_rows{},named_rows{},prior{},curve{},gap{};
    long named{},other{},both{},cancel{},full{};

    using Taps=std::array<int,6>;
#ifdef VERIFY_PATHS
    // Independent expansion by walking paths back from a single destination.
    template<class Net>
    static void walk(const Net& net,int i,int age,int sign,Taps& result) {
        assert(age<6);
        const auto& u=net.units[i];
        result[age]+=sign*u.sense;
        for (int j=u.begin;j<u.end;++j) {
            const auto& e=net.edges[j];
            assert(e.from<i);
            walk(net,e.from,age+1,sign*e.weight,result);
        }
    }
#endif

    template<class Net>
    void partition(const Net& net,int gain,const int* changed,const int* base,int* out) {
        assert(frozen && mode>=1 && mode<=3 && net.size()<=6);
        Taps paths[6]{};
        int delta[2][kActions]{};
        for (int i=0;i<net.size();++i) {
            const auto& u=net.units[i];
            auto& v=paths[i];
            v[0]=u.sense;
            for (int j=u.begin;j<u.end;++j) {
                const auto& e=net.edges[j];
                assert(e.from<i);
                for (int k=0;k<=e.from;++k) v[k+1]+=e.weight*paths[e.from][k];
            }
#ifdef VERIFY_PATHS
            Taps back{};
            walk(net,i,0,1,back);
            assert(back==v);
#endif
            const int direction=sgn(u.out[0]-u.out[5]);
            auto oriented=v;
            for (int& x:oriented) x*=direction;
            const bool p=oriented==Taps{0,-1,1};
            const bool c=oriented==Taps{1,-2,1};
            const bool g=oriented==Taps{-1,0,1};
            const bool selected=p || c || g;
            ++eligible_rows;
            named_rows+=selected;
            prior+=p;
            curve+=c;
            gap+=g;
            const int diff=gain*(sgn(changed[i])-sgn(net.h[i]));
            for (int k=0;k<kActions;++k) delta[!selected][k]+=u.out[k]*diff;
        }
        bool x=false,y=false,d=false;
        for (int k=0;k<kActions;++k) {
            x|=delta[0][k]!=0;
            y|=delta[1][k]!=0;
            d|=out[k]!=base[k];
            assert(out[k]-base[k]==delta[0][k]+delta[1][k]);
            if (mode>=2) out[k]=base[k]+delta[mode-2][k];
        }
        named+=x;
        other+=y;
        both+=x&&y;
        cancel+=x&&y&&!d;
        full+=d;
    }

    void emit() const {
        for (long n:{eligible_rows,named_rows,prior,curve,gap,named,other,both,cancel,full})
            std::cout<<n<<',';
    }
};
