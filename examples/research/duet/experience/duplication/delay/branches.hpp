void branches(const Arena& z,const Monitor& w,unsigned seed,unsigned novel) {
    assert(w.arm==2 && !extra::law && w.target==4);
    const int entry=holders(z);
    const std::string base=std::getenv("DUET_VOTES");
    std::ofstream out(base+".csv");
    assert(out);
    for (unsigned field:{seed,novel}) for (int mask=0;mask<=3;++mask) {
        auto world=std::make_unique<Arena>(z);
        auto m=std::make_unique<Monitor>(w);
        m->q={};
        m->pool=false;
        m->frozen=true;
        m->extra_ticks=0;
        m->intervention=1;
        m->mask_votes=mask;
        for (int j=0;j<kCapacity;++j) if (world->w.alive(j))
            m->group[j]=difference(world->net[j]);
        const Habitat env(field,interleaved,3,limit,60);
        const auto count=world->w.header()[kMutationCount];
        auto r=play(*world,env,14400,384,false,Test{},*m);
        assert(count==world->w.header()[kMutationCount] && !r.changes.point_changes &&
               !r.changes.up_attempts && !r.changes.down_attempts && r.births==m->audited_births &&
               m->flow.opportunities==w.flow.opportunities && m->q.paid==m->q.billed);
        out<<field<<','<<mask<<','<<entry<<','<<holders(*world);
        for (long x:{r.active,r.ticks,r.decisions,r.births,m->q.paid,m->q.exposure,
                     m->extra_ticks,r.altered}) out<<','<<x;
        out<<'\n';
        snapshot(*world,base+"."+std::to_string(field)+"."+std::to_string(mask));
    }
    out.close();
    assert(out);
}
