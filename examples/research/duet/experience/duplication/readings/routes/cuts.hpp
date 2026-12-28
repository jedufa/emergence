// Complete the subset cube and compress only the opposing sensory term.
void explore(const Arena& src,const Sense& parent,const Habitat& env,unsigned seed,
             const std::string& path) {
    std::ofstream out(path+".routes");
    assert(out);
    out<<"seed,mask,active,ticks,decisions,births,paid,altered\n";
    for (int mask=4;mask<=9;++mask) {
        auto z=std::make_unique<Arena>(src);
        auto w=std::make_unique<Sense>(parent);
        w->pool=false;
        w->frozen=true;
        w->q={};
        extra::cut=mask;
        const auto m=z->w.header()[kMutationCount];
        const auto c=play(*z,env,14400,384,false,Test{},*w);
        assert(z->w.header()[kMutationCount]==m && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
        out<<seed<<','<<mask;
        for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered}) out<<','<<x;
        out<<'\n';
        save_state(*z,path+".mask"+std::to_string(mask));
        extra::cut=0;
    }
    out.close();
    assert(out);
}
