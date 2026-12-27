// Private build inside opening/long.cpp. No access to these probes by agents.
struct Natural : NoNew {
    // -1 ordinary history, -2 measurement, 0 control, 1..3 D→E, 4..6 C→B.
    int mode{-1};
    long possible[2]{}, sampled{};

    struct Counts {
        long eligible{},unequal{},scores{},actions{},to_food{},to_rest{};
        void emit() const {
            for (auto v:{eligible,unequal,scores,actions,to_food,to_rest}) std::cout<<v<<',';
        }
    };
    Counts counts[2][2]{};
    // The two low bit pairs encode first tied and first unequal choice changes.
    // 0 absent, 1 unchanged, 2 changed. Track one pair per exact context.
    std::unordered_map<std::uint64_t,unsigned char> first[2];

    static bool ready(int op,const Circuit& net,const Trace& h) {
        return op==0 ? net.size()>=4 && h.age>=5 : net.size()>=3 && h.age>=3;
    }

    static bool evaluate(int op,const Circuit& net,const Trace& h,int gain,int* out) {
        const int to=op ? 3 : 4,from=op ? 2 : 5;
        int state[128];
#ifdef COPY_RING
        auto tmp=h;
        tmp.value[(h.age-to)%128]=h.back(from);
        tmp.replay(net,limit,state,128);
#else
        h.replay(net,limit,state,128,to,h.back(from));
#endif
        net.scores(state,gain,out);
        return h.back(to)!=h.back(from);
    }

    bool intervene(const Circuit& net,const Trace& h,int gain,int* scores) {
        if (mode<=0) return false;
        assert(frozen && mode<=6);
        const int op=(mode-1)/3,gate=(mode-1)%3;
        if (!ready(op,net,h)) return false;
        const int group=h.back(1)!=h.back(2);
        ++possible[group];
        if (gate && gate!=group+1) return false;
        ++NoNew::eligible;
        int adjusted[kActions];
        const bool different=evaluate(op,net,h,gain,adjusted);
        different_reading+=different;
        const bool delta=!std::equal(adjusted,adjusted+kActions,scores);
        assert(!delta || different);
        std::copy_n(adjusted,kActions,scores);
        return delta;
    }

    int probe(const Arena& z,int j,const std::uint8_t* row,uint2 key,const int* baseline,bool bad) {
        assert(mode==-2 && frozen);
        ++sampled;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        int state[128];
        h.replay(net,limit,state,128);
        assert(std::equal(net.h.begin(),net.h.end(),state));
        auto choice=[&](const int* s) {
            return controller_action(row,j,memory::mask & ~kMutation,key,0,s);
        };
        const int actual=choice(baseline);
        if (!ready(1,net,h)) return actual;
        const int group=h.back(1)!=h.back(2);
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        const int resource=field<std::uint16_t>(row,kResourceOffset)[site];
        const int trait=field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)];
        const int harvest=(bad ? -1 : 1)*std::min(resource,4+(abs(trait)&3));
        const int age=field<std::uint16_t>(row,kAgeOffset)[j];
        const int energy=field<std::int16_t>(row,kEnergyOffset)[j];
        assert(site<1024 && age==h.age && energy==h.back(1) && energy>0);
        const auto context=(((std::uint64_t(age)*32768+energy)*1024+site)*16+harvest+7);
        for (int op:{0,1}) {
            if (!ready(op,net,h)) continue;
            int altered[kActions];
            const bool different=evaluate(op,net,h,z.env.gain,altered);
            const bool delta=!std::equal(altered,altered+kActions,baseline);
            const int other=choice(altered);
            assert((!delta || different) && (actual==other || delta));
            auto& c=counts[op][group];
            ++c.eligible;
            c.unequal+=different;
            c.scores+=delta;
            c.actions+=actual!=other;
            c.to_food+=actual==0 && other==5;
            c.to_rest+=actual==5 && other==0;
            auto& code=first[op][context];
            if (!(code & (3<<(2*group)))) code|=(1+(actual!=other))<<(2*group);
        }
        return actual;
    }

    void emit() const {
        std::cout<<mode<<','<<possible[0]<<','<<possible[1]<<','<<sampled<<',';
        for (int op:{0,1}) {
            for (const auto& c:counts[op]) c.emit();
            long cells[4]{};
            for (const auto& [context,code]:first[op]) {
                const int a=code&3,b=code>>2;
                if (a && b) ++cells[(a-1)*2+b-1];
            }
            for (auto n:cells) std::cout<<n<<',';
        }
    }
};
