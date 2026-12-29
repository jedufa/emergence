// Read only completed boundaries. A birth may reuse a slot on its death tick.
std::ofstream exits;
std::uint64_t prior_uid[kCapacity]{};

void observe_window(Arena& z, std::uint64_t tick) {
    const auto now=tick+1;
    if (now<57600) return;
    assert(z.w.header()[kNextAbsoluteTick]==now);
    int living=0, reuse=0;
    exits<<now<<' '<<z.live();
    for (int j=0;j<kCapacity;++j) {
        const auto uid=z.w.alive(j) ? z.w.ids()[j] : 0;
        if (uid) {
            assert(member[j].uid==uid);
            ++living;
        }
        if (now>57600) {
            const auto prior=prior_uid[j];
            const auto& death=z.w.events[j];
            const auto& birth=z.w.events[kCapacity+j];
            assert((death.event_kind==1)==bool(prior && uid!=prior));
            assert((birth.event_kind==2)==bool(uid && uid!=prior));
            if (death.event_kind==1) {
                assert(death.absolute_tick==tick && death.agent_id==prior);
                exits<<' '<<prior;
                reuse+=uid!=0;
            }
            if (birth.event_kind==2)
                assert(birth.absolute_tick==tick && birth.agent_id==uid);
        }
        prior_uid[j]=uid;
    }
    assert(living==z.live());
    exits<<' '<<reuse<<'\n';
}
