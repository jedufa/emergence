// Fixed-budget optimization of detached input histories only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int inputs=27, nsigns=729, nweights=117649, words=(nweights+63)/64;
using Circuit=std::array<int,inputs>;
using Vector=std::array<int,6>;
using Bits=std::array<std::uint64_t,words>;
using Class=std::array<int,16>;
struct Sample {
    std::array<Class,16> x{};
    Class label{};
    explicit Sample(int order) {
        for(int i=0;i<16;++i) {
            const int a=(i>>2)&1, low=(i>>1)&1, q=i&1, g=6+(i>>3);
            int k=7-g; // zero before exposure leaves a reset state unchanged
            auto cue=[&](int bit) {
                x[k++][i]=bit?72:24;
                x[k++][i]=(bit^order)?72:24;
            };
            cue(a); x[k++][i]=low?12:84; x[k++][i]=48;
            cue(1-a); x[k++][i]=low?84:12;
            for(int j=0;j<g;++j) x[k++][i]=48;
            cue(q);
            label[i]=(a^low^q)?-1:1;
            if(k!=16) throw std::runtime_error("history length");
        }
    }
};

Vector decode(int code,int radix) {
    Vector out{};
    for(int& w:out) {
        w=code%radix-radix/2;
        code/=radix;
    }
    return out;
}

struct Oracle {
    std::vector<Bits> good{nsigns};
    Oracle() {
        for(int motor=0;motor<nweights;++motor) {
            auto w=decode(motor,7);
            for(int s=0;s<nsigns;++s) {
                auto h=decode(s,3);
                int z=0;
                for(int j=0;j<6;++j) z+=h[j]*w[j];
                if(z>0) good[s][motor/64]|=std::uint64_t(1)<<(motor%64);
            }
        }
    }
    int solve(const Class& oriented) const {
        for(int i=0;i<words;++i) {
            std::uint64_t v=good[oriented[0]][i];
            for(int j=1;v && j<16;++j) v&=good[oriented[j]][i];
            if(v) return 64*i+__builtin_ctzll(v);
        }
        return -1;
    }
};

struct Result {
    int rank,motor;
};

Result evaluate(const Circuit& c,const Sample& a,const Oracle& oracle,int method) {
    std::array<Class,6> h{};
    for(const auto& x:a.x) {
        // Descending order reads only the previous tick, including diagonal.
        int k=inputs;
        for(int j=5;j>=0;--j) {
            k-=j+2;
            Class values;
            for(int r=0;r<16;++r) values[r]=x[r]*c[k];
            for(int l=0;l<=j;++l)
                for(int r=0;r<16;++r) values[r]+=h[l][r]*c[k+1+l];
            for(int r=0;r<16;++r) h[j][r]=std::clamp(values[r],-1023,1023);
        }
    }
    Class sign{},oriented{};
    for(int i=5;i>=0;--i) {
        for(int r=0;r<16;++r) sign[r]=3*sign[r]+1+(h[i][r]>0)-(h[i][r]<0);
    }
    for(int r=0;r<16;++r) oriented[r]=a.label[r]>0?sign[r]:728-sign[r];
    int compatible=0,distinct=0,values=0;
    for(int u:oriented) for(int v:oriented)
        compatible+=(u!=364 && v!=364 && u+v!=728);
    for(int u=0;u<16;++u) if(a.label[u]>0) {
        for(int v=0;v<16;++v) if(a.label[v]<0) {
            distinct+=(sign[u]!=sign[v]);
            bool diff=false;
            for(int j=0;j<6;++j) diff|=(h[j][u]!=h[j][v]);
            values+=diff;
        }
    }
    return {((method==2?compatible:0)*65+distinct)*65+values,
            compatible==256?oracle.solve(oriented):-1};
}

int draw(std::mt19937& gen,int n) {
    // Rejection yields identical unbiased indices on different C++ libraries.
    const std::uint64_t total=std::uint64_t(1)<<32;
    std::uint64_t x;
    do { x=gen(); } while(x>=total-total%n);
    return int(x%n);
}

void run(int family,int restart,int method,int limit,const Sample& sample,const Oracle& oracle) {
    std::mt19937 gen(20261229u+1000*family+restart);
    Circuit parent{};
    int score=-1;
    for(int trial=1;trial<=limit;++trial) {
        Circuit c=parent;
        if(!method || trial==1) {
            for(int& v:c) v=draw(gen,3)-1;
        } else {
            int& v=c[draw(gen,inputs)];
            v=v==0?(draw(gen,2)?1:-1):0;
        }
        Result r=evaluate(c,sample,oracle,method);
        if(r.rank>=score) {
            parent=c;
            score=r.rank;
        }
        if(r.motor>=0 || trial==limit) {
            std::cout<<family<<' '<<restart<<' '<<method<<' '<<trial<<' '<<r.motor<<' ';
            for(int v:r.motor>=0?c:parent) std::cout<<v+1;
            std::cout<<' '<<score<<'\n';
            return;
        }
    }
}
} // namespace

int main(int argc,char** argv) {
    if(argc!=4) return 1;
    const int first=std::stoi(argv[1]),last=std::stoi(argv[2]),limit=std::stoi(argv[3]);
    if(first<0 || last>64 || first>=last || limit<1 || limit>32768) return 2;
    const Oracle oracle;
    for(int family=0;family<2;++family) {
        const Sample sample(family);
        for(int i=first;i<last;++i) for(int method=0;method<3;++method)
            run(family,i,method,limit,sample,oracle);
    }
}
