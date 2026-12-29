// Disposable CPU observer. Only the original calls to decision() advance time.
namespace crossed {
struct Record {
    std::vector<std::uint8_t> row;
    decltype(live_score) inputs{};
    int slot{}, balance{}, action{}, motor[kActions]{};
};

std::vector<Record> tape[2][2];  // switch / reset, negative / positive
Record* pending=nullptr;

void before(const Arena& z,int j,int sign,bool reset,int t) {
    auto& path=tape[reset][sign>0];
    assert(!pending && !snapshot_target && int(path.size())==t);
    auto& p=path.emplace_back();
    p.slot=j;
    p.balance=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
    z.net[j].scores(z.net[j].h.data(),z.env.gain,p.motor);
    if (!reset) {
        p.row.resize(kStateBytes);
        snapshot_target=p.row.data();
    }
    pending=&p;
}

void after() {
    assert(pending && live_score.calls==1 && !live_score.enabled);
    pending->inputs=live_score;
    pending->action=gate::action[pending->slot];
    pending=nullptr;
    snapshot_target=nullptr;
}

void compare(const Record& p,const Record& q) {
    assert(!pending && !snapshot_target && p.slot==q.slot);
    assert(!(memory::mask&kRandomTies) && p.row.size()==kStateBytes);
    const int j=p.slot;
    const auto saved=live_score;
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,p.row.data(),kStateBytes);
    const auto* header=field<std::uint64_t>(row,kHeaderOffset);
    const auto key=rng_tick_key(header,header[kNextAbsoluteTick]);
    const int site=field<std::uint16_t>(row,kPositionOffset)[j];
    auto& scent=field<std::uint16_t>(row,kScentOffset)[site];
    auto& balance=field<std::int16_t>(row,kEnergyOffset)[j];
    assert((scent==0 || scent==128) && p.inputs.features[8]==int(scent)/4-16);
    assert(p.balance==balance || p.balance==balance+1);
    // Native debit() corrects scores to the pre-fee bin. Use the same
    // bin directly on the copy, with an uncompensated memory adjustment.
    for (int mode:{0,1,2}) {
        balance=mode==2 ? q.balance : p.balance;
        const auto* motor=mode==1 ? q.motor : p.motor;
        for (int x:{-16,16}) {
            scent=4*(x+16);
            live_score={};
            live_score.enabled=true;
            const int a=controller_action(row,j,memory::mask&~kMutation,key,0,motor);
            assert(live_score.calls==1 && live_score.features[8]==x);
            assert(live_score.features[1]==clamp_i8(int(balance)/8-16));
            for (int k=0;k<kFeatures;++k) if (k!=1 && k!=8)
                assert(live_score.features[k]==p.inputs.features[k]);
            if (!mode && x==p.inputs.features[8]) {
                assert(a==p.action);
                assert(std::equal(p.inputs.scores,p.inputs.scores+kActions,live_score.scores));
            }
            std::cout<<' '<<a;
            for (int s:live_score.scores) std::cout<<' '<<s;
        }
    }
    live_score=saved;
}

void finish(int stock) {
    for (int sign:{-1,1}) for (int reset:{0,1}) {
        const auto& left=tape[0][sign>0];
        const auto& right=tape[reset][reset ? sign>0 : sign<0];
        for (std::size_t t=0;t<std::min(left.size(),right.size());++t) {
            std::cout<<"cross "<<stock<<' '<<sign<<' '<<reset<<' '<<t;
            compare(left[t],right[t]);
            std::cout<<'\n';
        }
    }
    for (auto& arm:tape) for (auto& path:arm) path.clear();
}
}
