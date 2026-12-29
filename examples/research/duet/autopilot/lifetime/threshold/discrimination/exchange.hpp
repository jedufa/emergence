// Included inside the replay fixture's private namespace.
void transfer_pair(const Arena& src, const RosterSample& parent, const Design& d,
                   int left, int right, int split) {
    std::cout<<"pair "<<left<<' '<<right<<' '<<split<<'\n';
    std::unique_ptr<Arena> before[2];
    for (int side:{0,1}) {
        const int order=side ? right : left;
        auto& copy=before[side];
        copy=std::make_unique<Arena>(src);
        auto w=observer(parent);
        Offer env(transfer::key);
        for (int i=0;i<split;++i) {
            target_stock=std::min(d.cap[i],75);
            decision(*copy,*w,env,0,40,(order>>(9-i))&1);
            assert(copy->live() && gate::action[0]==5);
        }
    }
    for (auto k:{kEnergyOffset,kHealthOffset}) {
        assert(field<std::int16_t>(before[0]->w.row,k)[0]==
               field<std::int16_t>(before[1]->w.row,k)[0]);
    }
    for (int side:{0,1}) for (int arm=0;arm<4;++arm) {
        std::cout<<"branch "<<side<<' '<<arm<<'\n';
        auto copy=std::make_unique<Arena>(*before[side]);
        auto& h=copy->net[0].h;
        if (arm==1) h=before[side]->net[0].h;
        if (arm==2) h=before[1-side]->net[0].h;
        if (arm==3) for (auto& x:h) x=0;
        auto w=observer(parent);
        Offer env(transfer::key);
        for (int i=split;i<=10;++i) {
            const bool extra=i==10;
            target_stock=extra ? d.cap[i] : std::min(d.cap[i],75);
            const bool good=extra || ((left>>(9-i))&1);
            decision(*copy,*w,env,0,40,good);
            if (!copy->live() || gate::action[0]!=5) break;
            if (i>=9) {
                target_stock=d.cross[i+1];
                tests(*copy,parent,0,true);
            }
        }
    }
}

void transfers(const Arena& src, const RosterSample& parent, const Design& d) {
    for (int a=0;a<1024;++a) if (d.complete[a]) {
        for (int i=0;i<7;++i) {
            const int pair=(a>>(8-i))&3;
            const int b=a^(3<<(8-i));
            if (pair==(i%2 ? 1 : 2) && d.complete[b])
                transfer_pair(src,parent,d,a,b,i+2);
        }
    }
}
