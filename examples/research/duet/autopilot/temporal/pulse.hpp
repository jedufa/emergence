// Time-limited substitutions use the original balance history and leave the stored state alone.
struct Pulse : Vote {
    int from,until,lag;
    bool use;
    long enter=-1,release=-1,low_in=-1,low_out=-1,low_in_at=-1,low_out_at=-1;
    mutable long eligible=0,alterations=0;
    Pulse(const LongWatch& w,int mode,int begin,int end,int level,bool active):
        Vote(w,mode),from(begin),until(end),lag(level),use(active) {}
    void combine(const Arena& z,int j,int* dest,ReadingCounts& stats) const {
        if(!use) { Vote::combine(z,j,dest,stats); return; }
        const int time=static_cast<int>(field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick])-57600;
        const auto& h=z.record[j]; const auto &net=z.net[j];
        if(time<from || time>=until || net.size()<lag || h.age<lag) return;
        ++eligible;
        int values[128],score[kActions];
        h.replay(net,limit,values,128,lag,h.back(lag-1));
        net.scores(values,z.env.gain,score);
        if(!std::equal(score,score+kActions,dest)) {
            ++stats.altered;
            ++alterations;
        }
        std::copy_n(score,kActions,dest);
    }
    void after(Arena& z,std::uint64_t tick) {
        LongWatch::after(z,tick);
        const int t=static_cast<int>(tick+1)-57600;
        assert(z.w.header()[kNextAbsoluteTick]==tick+1);
        const int n=z.live();
        if(t==from) enter=n;
        if(t==until) release=n;
        if(t>from && t<=until && (low_in<0 || n<low_in)) { low_in=n; low_in_at=t; }
        if(t>until && (low_out<0 || n<low_out)) { low_out=n; low_out_at=t; }
    }
    void emit() const {
        std::cout<<"OBS";
        for(auto v:{enter,release,low_in,low_in_at,low_out,low_out_at,eligible,alterations})
            std::cout<<','<<v;
        std::cout<<'\n';
    }
};
