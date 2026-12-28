void fields(const Arena& src,const Sense& parent,unsigned seed,int period,
            const std::string& path) {
    std::ofstream out(path+".fields");
    assert(out);
    out<<"seed,period,field,lag,active,ticks,decisions,births,paid,altered,good,bad,earned,lost\n";
    for (unsigned field:{1597218137u,1597231518u,1597244899u}) for (int lag:{0,2,3,4}) {
        auto z=std::make_unique<Arena>(src);
        auto w=std::make_unique<Sense>(parent);
        w->pool=false;
        w->frozen=true;
        w->q={};
        const Habitat env(field,interleaved,period,limit,60);
        extra::cut=lag;
        const auto m=z->w.header()[kMutationCount];
        const auto c=play(*z,env,14400,384,false,Test{},*w);
        assert(z->w.header()[kMutationCount]==m && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
        out<<seed<<','<<period<<','<<field<<','<<lag;
        for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                     c.good,c.bad,c.earned,c.lost}) out<<','<<x;
        out<<'\n';
        save_state(*z,path+".field."+std::to_string(field)+"."+std::to_string(lag));
        extra::cut=0;
    }
    out.close();
    assert(out);
}
