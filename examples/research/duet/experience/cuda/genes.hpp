// Fixed-storage S2400 port of growth/genome.hpp, duplication/spare.hpp
// and linkage/rows.hpp. Include after the W32 counter_rng* definitions.
// One thread owns the newborn. Neither parent can alias the destination.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define DUET_HD __host__ __device__
#define DUET_D __device__
#else
#define DUET_HD
#define DUET_D
#endif

namespace mem {
constexpr int capacity=6, actions=7, limit=1023;
DUET_HD constexpr int length(int n) { return n*(n+9); }
DUET_HD constexpr int input(int i) { return length(i); }
DUET_HD constexpr int motor(int i,int k) { return length(i)+2+k; }
DUET_HD constexpr int link(int i,int j) {
    return i>=j ? length(i)+9+2*j : length(j)+10+2*i;
}
DUET_HD constexpr int sign(int x) { return (x>0)-(x<0); }

// The two-unit experiment assigned the first 22 draws in a different
// order. Absent addresses on a one-unit strand consume their slots too.
DUET_HD constexpr int legacy(int k) {
    if (k<2) return input(k);
    if (k<4) return input(k-2)+1;
    if (k<8) return link((k-4)/2,(k-4)%2);
    if (k<22) return motor(k%2,(k-8)/2);
    return k;
}

struct Strand {
    std::int8_t bases[length(capacity)];
    std::uint8_t size, reserved;
    std::uint32_t tags[3];

    DUET_HD int read(int k) const { return k<length(size) ? bases[k] : 0; }
    DUET_HD bool marked(int k) const { return (tags[k>>5]>>(k&31))&1u; }
    DUET_HD void mark(int k,bool value) {
        const auto mask=1u<<(k&31);
        auto& word=tags[k>>5];
        word=value ? word|mask : word&~mask;
    }
    DUET_HD unsigned marks() const {
        unsigned n=0;
        for (auto v:tags) {
#ifdef __CUDA_ARCH__
            n+=__popc(v);
#else
            for (;v;v&=v-1) ++n;
#endif
        }
        return n;
    }
};

struct Genes {
    Strand copy[2];
    std::uint8_t silent[2][2];  // independently mutating size controls

    DUET_HD void reset(int n=0) {
        *this=Genes{};
        for (auto& s:copy) s.size=n;
        for (auto& q:silent) q[0]=q[1]=n;
    }
    DUET_HD int size() const { return copy[0].size>copy[1].size ? copy[0].size : copy[1].size; }
    DUET_HD int get(int k) const { return copy[0].read(k)+copy[1].read(k); }
    DUET_HD unsigned marks() const { return copy[0].marks()+copy[1].marks(); }

    // One withdrawal at the branch boundary. Unremoved markers remain
    // available to observers. The caller re-expresses and replays history.
    DUET_HD unsigned remove(int mode) {
        if (!mode) return 0;
        unsigned removed=0;
        for (auto& s:copy) for (int k=0;k<length(s.size);++k) {
            const bool third=k>=length(2) && k<length(3);
            if (s.marked(k) && (mode==1 || (mode==2 && third) || (mode==3 && !third))) {
                s.bases[k]=0;
                s.mark(k,false);
                ++removed;
            }
        }
        return removed;
    }
};

struct Net {
    int h[capacity];
    std::int8_t sense[capacity], edges[capacity*(capacity-1)/2], out[capacity][actions];
    std::uint8_t width;

    DUET_HD int size() const { return width; }
    DUET_HD static int index(int i,int j) { return i*(i-1)/2+j; }
    DUET_HD void express(const Genes& g) {
        *this=Net{};
        width=g.size();
        for (int i=0;i<width;++i) {
            sense[i]=sign(g.get(input(i)));
            for (int j=0;j<i;++j) edges[index(i,j)]=sign(g.get(link(i,j)));
            for (int k=0;k<actions;++k) out[i][k]=g.get(motor(i,k));
        }
    }
    // Strict lower triangle. Descending order preserves the prior step
    // for every dependency, even if before and after are the same array.
    DUET_HD void apply(const int* before,int* after,int x) const {
        for (int i=width-1;i>=0;--i) {
            int v=sense[i]*x;
            for (int j=0;j<i;++j) v+=before[j]*edges[index(i,j)];
            after[i]=v>limit ? limit : (v < -limit ? -limit : v);
        }
    }
    DUET_HD void step(int x) { apply(h,h,x); }
    DUET_HD void scores(const int* values,int gain,int* dest) const {
        for (int k=0;k<actions;++k) dest[k]=0;
        for (int i=0;i<width;++i) {
            const int v=sign(values[i])*gain;
            for (int k=0;k<actions;++k) dest[k]+=v*out[i][k];
        }
    }
    // Structural upper bound from any input to a motor contrast.
    DUET_HD int depth() const {
        int longest[capacity],deepest=0;
        for (int i=0;i<width;++i) {
            int d=sense[i]!=0;
            for (int j=0;j<i;++j)
                if (edges[index(i,j)] && longest[j] && longest[j]>=d) d=longest[j]+1;
            longest[i]=d;
            if (d>deepest) for (int k=1;k<actions;++k)
                if (out[i][k]!=out[i][0]) deepest=d;
        }
        return deepest;
    }
};

struct GeneticCounts {
    unsigned additions,deletions,point_changes,up_attempts,down_attempts;
    unsigned eligible,populated,placed,inherited,lost;
    unsigned joint,packet_eligible,switched,changed,loci,copies,mosaics;
};

DUET_HD inline int move_size(int n,unsigned draw) {
    const unsigned r=draw&1023u;
    if (r<24) return n<capacity ? n+1 : n;
    if (r<48) return n>0 ? n-1 : n;
    return n;
}

DUET_D inline void mutate_strand(Strand& s,uint2 key,std::uint64_t child,
                                 int side,unsigned draw,GeneticCounts& q) {
    const int n=s.size;
    const int stop=n==1 ? length(2) : length(n);
    const auto donated=s.marks();
    for (int k=0;k<stop;k+=4) {
        const auto r=counter_rng4x32(key,0x71cf03u,child,side,k/4);
        for (int h=0;h<4 && k+h<stop;++h) {
            const unsigned v=h==0 ? r.x : h==1 ? r.y : h==2 ? r.z : r.w;
            if ((v&1023u)>=8) continue;
            const int site=legacy(k+h);
            if (site>=length(n)) continue;
            auto& base=s.bases[site];
            const int next=base+((v&1024u) ? 1 : -1);
            if (next>=-3 && next<=3) {
                ++q.point_changes;
                base=next;
                s.mark(site,false);
            }
        }
    }
    // Resize after point mutations. Clear discarded storage and marks
    // exactly once so a future extension starts blank.
    s.size=move_size(n,draw);
    q.up_attempts+=(draw&1023u)<24;
    q.down_attempts+=(draw&1023u)>=24 && (draw&1023u)<48;
    q.additions+=s.size>n;
    q.deletions+=s.size<n;
    for (int k=length(s.size);k<length(n);++k) {
        s.bases[k]=0;
        s.mark(k,false);
    }
    const auto kept=s.marks();
    q.inherited+=kept;
    q.lost+=donated-kept;
}

// Frozen branches alone use packet laws. Keep the chosen strand's size,
// row zero, silent counters and unshared suffix. Provenance follows loci.
DUET_D inline void send(Strand& s,const Strand& other,int law,uint2 key,
                        std::uint64_t child,int side,GeneticCounts& q) {
    const int common=s.size<other.size ? s.size : other.size;
    const auto initial=q.loci;
    q.joint+=common>=3;
    for (int row=1;row<common;++row) {
        ++q.packet_eligible;
        if (!law) continue;
        const auto draw=counter_rng32(key,0x71d56fu,child,side,law==3 ? 1 : row);
        if ((draw&7u)>=(law==1 ? 1u : 4u)) continue;
        ++q.switched;
        const auto before=q.loci;
        for (int k=length(row);k<length(row+1);++k) {
            const int p=k-length(row);
            if (law==4 && !(p==1 || k==length(row+1)-1 || (p>=10 && !(p&1)))) continue;
            q.loci+=s.bases[k]!=other.bases[k];
            s.bases[k]=other.bases[k];
            s.mark(k,other.marked(k));
        }
        q.changed+=q.loci>before;
    }
    if (q.loci!=initial) {
        ++q.copies;
        bool different=s.size!=other.size;
        for (int k=0;!different && k<length(s.size);++k) different=s.bases[k]!=other.bases[k];
        q.mosaics+=different;
    }
}

DUET_D inline void place(Strand& out,int site,int value,int mode,uint2 key,
                         std::uint64_t child,int side,GeneticCounts& q) {
    if (!value) return;
    if (mode==2) value=(counter_rng32(key,0x71d376u,child,side,site)&1u) ? 1 : -1;
    out.bases[site]=value;
    out.mark(site,true);
    ++q.placed;
}

// mode: 0 blank, 1 copy, 2 independently signed.
// law: 0 whole, 1 rare, 2 rows, 3 block, 4 inactive only.
// Caller validates parameters, zeroes q and aggregates per-birth results.
DUET_D inline void inherit(Genes& g,Net& net,const Genes& pa,const Genes& pb,
                           uint2 key,std::uint64_t child,bool mutate,int mode,int law,
                           GeneticCounts& q) {
    const auto bits=counter_rng32(key,0x71cf02u,child,0,0);
    int src=-1,side=-1;
    for (int a=0;a<2;++a) {
        const Genes& parent=a ? pb : pa;
        const int c=(bits>>a)&1u;
        auto& s=g.copy[a];
        s=parent.copy[c];
        if (mutate) {
            const auto draw=counter_rng4x32(key,0x71d101u,child,a,0);
            const int n=s.size;
            mutate_strand(s,key,child,a,draw.x,q);
            // At most one addition can be strictly above the opposite
            // strand. If both grew, only the last maximum can qualify.
            if (n && s.size>n && (!a || s.size>g.copy[0].size)) {
                src=int((std::uint64_t(draw.y)*n)>>32);
                side=a;
            }
        } else send(s,parent.copy[1-c],law,key,child,a,q);
        for (int i=0;i<2;++i) {
            int v=parent.silent[i][c];
            if (mutate) v=move_size(v,counter_rng32(key,0x71d102u+i,child,a,0));
            g.silent[i][a]=v;
        }
    }
    // The donor is the post-mutation *diploid* circuit. No new motor,
    // recurrent or outgoing connection is created.
    if (side>=0 && g.copy[side].size>g.copy[1-side].size) {
        ++q.eligible;
        if (mode) {
            auto& s=g.copy[side];
            const int n=s.size-1;
            const auto before=q.placed;
            place(s,input(n),sign(g.get(input(src))),mode,key,child,side,q);
            for (int j=0;j<src;++j)
                place(s,link(n,j),sign(g.get(link(src,j))),mode,key,child,side,q);
            q.populated+=q.placed>before;
        }
    }
    net.express(g);
}
} // namespace mem
#undef DUET_HD
#undef DUET_D
