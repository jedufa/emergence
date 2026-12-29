// Isolated W32 decisions in disposable copies of the archived fixture only.
#include "../transplant.cpp"

namespace {
enum QueryMode { normal, same, muted, rest_only, gather_only };

void offer(const Arena& src, const RosterSample& parent, int cue, bool good, QueryMode mode) {
    auto z=std::make_unique<Arena>(src);
    auto w=observer(parent);
    Offer env(transfer::key);
    auto& net=z->net[0];
    if (mode==same) net.h=src.net[0].h;
    if (mode>=muted) for (auto& u:net.units) u.out.fill(0);
    if (mode==rest_only || mode==gather_only) {
        // Replace only terminal votes. Keep the donor's private updater and body.
        const int chosen=mode==gather_only ? 5 : 0;
        auto* row=z->w.row;
        auto* p=field<std::int8_t>(row,kPolicyAllelesOffset);
        for (int h:{0,1}) for (int l=0;l<kPolicyLoci;++l)
            p[policy_allele_index(h,l,0)]=std::int8_t(l==chosen);
        express_genome(row,0);
    }
    decision(*z,*w,env,0,cue,good);
}

void tests(const Arena& src, const RosterSample& parent, int cue, bool full) {
    for (bool good:{false,true}) for (QueryMode mode:{normal,same,muted,rest_only,gather_only}) {
        if (!full && (mode==same || mode==muted)) continue;
        offer(src,parent,cue,good,mode);
    }
}

struct Design {
    int cap[14]{}, cross[14]{};
    bool seen[13][2047]{};
    bool complete[1024]{};
};

void path(const Arena& src, const RosterSample& parent, Design& d, int n, int code, int side) {
    std::cout<<"path "<<n<<' '<<code<<' '<<side<<'\n';
    auto z=std::make_unique<Arena>(src);
    auto w=observer(parent);
    Offer env(transfer::key);
    const bool paired=side==1 || side==2;
    for (int i=0;i<n;++i) {
        const bool good=(code>>(n-i-1))&1;
        const bool higher=(good!=(i>=n/2))!=(side==2);
        target_stock=side==3 && i>=10 ? d.cap[i] : std::min(d.cap[i],75);
        decision(*z,*w,env,0,paired ? (higher ? 41 : 39) : 40,good);
        if (!z->live() || gate::action[0]!=5) return;
    }
    if (n==10 && side==0) d.complete[code]=true;
    if (side==3) {
        target_stock=d.cross[n];
        tests(*z,parent,0,true);
    } else {
        for (int stock:{std::min(d.cap[n],38),std::min(d.cap[n],75),d.cross[n]}) {
            target_stock=stock;
            for (int cue:{39,41,0,62,-15}) {
                if (paired && cue!=39 && cue!=41) continue;
                tests(*z,parent,cue,!paired);
            }
        }
        if (!paired) {
            const int h=z->net[0].h.at(1);
            assert(h>=-1023 && h<=1023);
            if (!d.seen[n][h+1023]) {
                d.seen[n][h+1023]=true;
                for (int stock=7;stock<=d.cap[n];++stock) {
                    target_stock=stock;
                    offer(*z,parent,0,true,normal);
                }
            }
        }
    }
    if (!paired && n>=10) {
        target_stock=d.cap[n];
        decision(*z,*w,env,0,40,true);
        if (!z->live() || gate::action[0]!=5) return;
        target_stock=d.cross[n+1];
        tests(*z,parent,0,true);
    }
}

#include "exchange.hpp"
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    diagonal::enabled=true;
    gate::duration=0;
    auto z=create(transfer::key,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,transfer::key,true);
    isolate(*z,0);
    transfer::setup(*z);
    auto meter=std::make_unique<RosterSample>(argv[1]);
    meter->seed=transfer::key;
    meter->prefix.close();
    meter->closed=true;
    assert(z->w.positions()[0]==0 && (trait(z->w,0,2)&3)==3 &&
           (trait(z->w,0,6)&127)==25 && (trait(z->w,0,1)&1)==0);
    if (!transfer::read(0,1)) {
        auto w=observer(*meter);
        target_stock=0;
        Offer env(transfer::key);
        for (int i=0;i<14;++i) {
            assert(z->live());
            decision(*z,*w,env,0,0,true);
            assert(gate::action[0]==5);
        }
    } else {
        Design d;
        for (auto& c:d.cap) c=transfer::read(7,159);
        for (int n:{6,8,10,11,12,13}) d.cross[n]=transfer::read(7,d.cap[n]);
        for (int n:{6,8,10,12}) for (int code=0;code<1<<n;++code) {
            int k=0;
            for (int i=0;i<n;++i) k+=(code>>i)&1;
            if (k==n/2) for (int side=0;side<(n==12 ? 4 : 3);++side)
                path(*z,*meter,d,n,code,side);
        }
        transfers(*z,*meter,d);
    }
    return std::cout.flush() ? 0 : 1;
}
