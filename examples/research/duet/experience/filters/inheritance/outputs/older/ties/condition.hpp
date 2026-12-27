// The gate is evaluated on actual balances, before any substitution for scoring.
struct Conditional : Older {
    long possible[2]{},sampled[2]{},probe_scores[2]{},probe_actions[2]{};
    long to_gather[2]{},to_rest[2]{};

    template<class Net,class History>
    void change(const Net& net,const History& h,int gain,int bound,int* actual) {
        if (variant<0 || h.age<5 || net.size()<4) return;
        const int group=h.back(1)==h.back(2) ? 0 : 1;
        ++possible[group];
        if (variant==1 || variant==group+2) {
            // The older-reading driver calls its unconditional D-to-E operation 2.
            const int selected=variant;
            variant=2;
            Older::change(net,h,gain,bound,actual);
            variant=selected;
        }
    }

    int probe(const Arena& z,int j,const std::uint8_t* row,uint2 key,const int* baseline) {
        const auto initial=scores[1],votes=choices[1],food=gather[1],pause=rest[1];
        const int result=Older::probe(z,j,row,key,baseline);
        const auto& h=z.record[j];
        if (h.age>=5 && z.net[j].size()>=4) {
            const int group=h.back(1)==h.back(2) ? 0 : 1;
            ++sampled[group];
            probe_scores[group]+=scores[1]-initial;
            probe_actions[group]+=choices[1]-votes;
            to_gather[group]+=gather[1]-food;
            to_rest[group]+=rest[1]-pause;
        } else {
            assert(initial==scores[1] && votes==choices[1]);
        }
        return result;
    }

    void emit() const {
        for (int i=0;i<2;++i)
            for (long x:{possible[i],sampled[i],probe_scores[i],probe_actions[i],to_gather[i],to_rest[i]})
                std::cout<<x<<',';
        Older::emit();
    }
};
