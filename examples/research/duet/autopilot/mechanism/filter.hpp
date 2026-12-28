#include <map>
using Signature=std::array<int,7>;
struct Filter : Vote {
    int op;
    Signature target;
    Signature labels2[kCapacity][6]{};
    mutable std::map<Signature,long> changes;
    Filter(const LongWatch& w,int mode,int code,Signature sig):Vote(w,mode),op(code),target(sig){}
    static bool known(const Signature& s){
        return s==Signature{1,0,-1,1} || s==Signature{1,1,-2,1} || s==Signature{1,-1,0,1};
    }
    int classify(const Arena& z,int j) {
        const auto& net=z.net[j];
        const int flags=Vote::classify(z,j);
        for(int i=0;i<net.size();++i){
            auto& out=net.units[i].out;
            auto& s=labels2[j][i];
            int weight=sgn(out[0]-out[5]);
            s[0]=int(weight!=0);
            prospect::Taps t{};
            prospect::walk(net,i,0,weight ? weight : 1,t);
            std::copy_n(t.begin(),6,s.begin()+1);
        }
        return flags;
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key){
        LongWatch::birth(z,j,e,key);
        classify(z,j);
    }
    void combine(const Arena& z,int j,int* dest,ReadingCounts& stats) const {
        if(op==1) return; // the regular sustained restriction is already active
        const auto& h=z.record[j]; const auto& net=z.net[j];
        const int lag=op==7?4:3;
        if(net.size()<lag || h.age<lag) return;
        int other[128],score[kActions];
        h.replay(net,limit,other,128,lag,h.back(lag-1));
        for(int i=0;i<net.size();++i){
            const auto& s=labels2[j][i];
            if(op==0 && sgn(other[i])!=sgn(net.h[i])){
                const auto& out=net.units[i].out;
                bool nonzero=false;
                for(int k=0;k<kActions;++k) nonzero|=out[k]!=0;
                if(nonzero) ++changes[s];
            }
            bool remove=op==2 || op==7 || (op==3 && known(s)) || (op==4 && !known(s))
                       || (op==5 && s==target) || (op==6 && s!=target);
            if(!remove) other[i]=net.h[i];
        }
        if(!op) { Vote::combine(z,j,dest,stats); return; }
        net.scores(other,z.env.gain,score);
        stats.altered+=!std::equal(score,score+kActions,dest);
        std::copy_n(score,kActions,dest);
    }
    void emit() const {
        for(auto& [key,v]:changes){
            std::cout<<"SIG";
            for(int x:key) std::cout<<','<<x;
            std::cout<<','<<v<<'\n';
        }
        std::cout<<"END\n";
    }
};
