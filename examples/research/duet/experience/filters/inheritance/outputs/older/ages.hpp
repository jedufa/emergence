// Continue the all-row C to B intervention. Each further substitution
// reads a genuine observation, including when multiple dates change.
struct Older : Partition {
    int variant{-1};
    long available{},different_age{},older_scores{},samples{};
    long scores[4]{},choices[4]{},gather[4]{},rest[4]{};

    template<class Net,class History>
    static void evaluate(int op,const Net& net,const History& h,int gain,int bound,int* out) {
        assert(net.size()<=6 && op>=0 && op<=4);
        const int n=std::min(net.size(),h.age);
#ifdef VERIFY_PATHS
        // Edit only a temporary ring buffer then call plain reconstruction.
        auto temp=h;
        auto fill=[&](int dst,int src) {
            if (h.age>=std::max(dst,src)) temp.value[(h.age-dst)%128]=h.back(src);
        };
        fill(3,2);
        if (op==1 || op==3) fill(6,5);
        if (op==2 || op==3) fill(4,5);
        if (op==4) for (int d=4;d<=6;++d) fill(d,2);
        int states[6]{};
        temp.replay(net,bound,states,128);
        const int* final=states;
#else
        // Re-run the clipped circuit in chronological order.
        int layers[2][6]{},before=0;
        for (int lag=n;lag>=1;--lag) {
            int read=lag;
            if (lag==3 || (op==4 && lag>=4)) read=2;
            if (lag==6 && (op==1 || op==3)) read=5;
            if (lag==4 && (op==2 || op==3) && h.age>=5) read=5;
            net.apply(layers[before],layers[1-before],h.back(read),bound);
            before=1-before;
        }
        const int* final=layers[before];
#endif
        if (op==4) {
            int two[6]{};
            h.replay(net,bound,two,2,0,0,true);
            assert(std::equal(two,two+net.size(),final));
        }
        net.scores(final,gain,out);
    }

    template<class Net,class History>
    void change(const Net& net,const History& h,int gain,int bound,int* actual) {
        if (variant<=0) return;
        const int n=std::min(net.size(),h.age);
        const bool f=(variant==1 || variant==3) && n>=6;
        const bool d=(variant==2 || variant==3) && n>=4 && h.age>=5;
        const bool all=variant==4 && n>=4;
        if (!(f || d || all)) return;
        ++available;
        bool difference=(f && h.back(6)!=h.back(5)) || (d && h.back(4)!=h.back(5));
        if (all) for (int i=4;i<=n;++i) difference|=h.back(i)!=h.back(2);
        different_age+=difference;
        int other_scores[kActions];
        evaluate(variant,net,h,gain,bound,other_scores);
        const bool differs=!std::equal(actual,actual+kActions,other_scores);
        assert(!differs || difference);
        older_scores+=differs;
        std::copy_n(other_scores,kActions,actual);
    }

    int probe(const Arena& z,int j,const std::uint8_t* row,uint2 key,const int* baseline) {
        ++samples;
        int score[kActions];
        auto choice=[&](const int* s) {
            return controller_action(row,j,memory::mask & ~kMutation,key,0,s);
        };
        const int actual=choice(baseline);
        for (int op=0;op<=4;++op) {
            evaluate(op,z.net[j],z.record[j],z.env.gain,limit,score);
            const bool delta=!std::equal(score,score+kActions,baseline);
            if (!op) {
                assert(!delta);
                continue;
            }
            const int other=choice(score);
            scores[op-1]+=delta;
            choices[op-1]+=actual!=other;
            gather[op-1]+=actual==0 && other==5;
            rest[op-1]+=actual==5 && other==0;
        }
        return actual;
    }

    void emit() const {
        for (long v:{available,different_age,older_scores,samples}) std::cout<<v<<',';
        for (int j=0;j<4;++j)
            for (long v:{scores[j],choices[j],gather[j],rest[j]}) std::cout<<v<<',';
        Partition::emit();
    }
};
