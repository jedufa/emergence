// Challenge only. Reconstruct the private readout on the ordinary energy
// and auxiliary tapes without changing the observation that gets recorded.
void schedule(const Arena& src,const Sense& parent,unsigned seed,const std::string& path) {
    std::ofstream out(path+".timing");
    assert(out);
    out<<"seed,phase,lag,active,ticks,decisions,births,paid,altered,good,bad,earned,lost\n";
    for (int d:{0,2,3,4}) for (int lag:{2,3,4}) {
        auto z=std::make_unique<Arena>(src);
        auto w=std::make_unique<Sense>(parent);
        w->pool=false;
        w->frozen=true;
        w->q={};
        Habitat env(seed,d ? interleaved : energy,d ? d : 1,limit,60);
        if (!d) env.ordinary=WorldRisk(seed,1);
        extra::cut=lag==2 ? 0 : lag;
        const auto m=z->w.header()[kMutationCount];
        const auto c=play(*z,env,14400,384,false,Test{},*w);
        assert(z->w.header()[kMutationCount]==m && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
        out<<seed<<','<<d<<','<<lag;
        for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                     c.good,c.bad,c.earned,c.lost}) out<<','<<x;
        out<<'\n';
        save_state(*z,path+".timing."+std::to_string(d)+"."+std::to_string(lag));
        extra::cut=0;
    }
    out.close();
    assert(out);
}
