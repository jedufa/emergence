// Challenge both packet implementations with distinct values at every row.
// No gridworld observations or selected outcomes enter these checks.
#include "rows.hpp"
using namespace linkage;

int main() {
    const uint2 key{1009,2927};
    long cases=0;
    for (int n=0;n<=6;++n) for (int m=0;m<=6;++m) for (int side:{0,1}) {
        Strand given,alternative;
        given.reset(n);
        alternative.reset(m);
        std::fill(given.bases.begin(),given.bases.end(),Allele(-1));
        std::fill(alternative.bases.begin(),alternative.bases.end(),Allele(1));
        for (auto law:{whole,rare,rows,block,inactive}) for (int id=1;id<=128;++id) {
            Dose q;
            auto inherited=given;
            send(inherited,alternative,law,key,id,side,q);
            assert(inherited.size==n && inherited.bases.size()==given.bases.size());
            const int count=std::max(0,std::min(n,m)-1);
            assert(q.eligible==count && q.joint==(count>=2));
            int changes=0,loci=0;
            for (int i=0;i<n;++i) {
                unsigned v=counter_rng32(key,0x71d56fu,id,side,law==block ? 1 : i)%8;
                const bool swap=(i && i<m && law!=whole && v<(law==rare ? 1u : 4u));
                changes+=swap;
                auto expect=[&](int k,bool silent) {
                    const bool moved=swap && (silent || law!=inactive);
                    assert(inherited.read(k)==(moved ? 1 : -1));
                    loci+=moved;
                };
                expect(input(i),false);
                expect(rank(i),true);
                for (int k=0;k<kActions;++k) expect(motor(i,k),false);
                for (int j=0;j<i;++j) {
                    expect(link(i,j),false);
                    expect(link(j,i),true);
                }
                expect(link(i,i),true);
            }
            assert(q.switched==changes && q.changed==changes && q.loci==loci);
            assert(q.copies==(changes>0) && q.mosaics==q.copies);
            if (law==block) assert(!q.switched || q.switched==q.eligible);
            send(inherited,alternative,law,key,id,side,q);
            // Replaying the same copy operation adds no new physical change.
            assert(q.switched==2*changes && q.changed==changes && q.loci==loci);
            ++cases;
        }
    }
    // A genuine change of donor need not make a mosaic. The two
    // strands can share row zero and differ only on row one.
    Strand base,other;
    base.reset(2);
    other.reset(2);
    other.bases[motor(1,5)]=1;
    Dose q;
    for (int id=1;id<256 && !q.switched;++id)
        send(base,other,rows,key,id,0,q);
    assert(q.switched==1 && q.changed==1 && q.loci==1 && q.copies==1 && !q.mosaics);
    std::cout<<cases<<" packet cases plus a non-mosaic change passed\n";
}
