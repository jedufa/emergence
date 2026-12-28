// Duet S2400 survey observer for the fixed, unquoted decimal wire schema.
// Input is one 68-byte metadata header and a complete native summary. Numeric
// ancestry masks can reach UINT64_MAX. No allocation, simulation or disk access.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace {
using u64 = std::uint64_t;
using i64 = std::int64_t;
using Row = std::array<u64,109>;

struct Reader {
    const char* p;
    const char* end;
    bool literal(std::string_view text) {
        if (std::size_t(end-p)<text.size() || std::string_view(p,text.size())!=text) return false;
        p+=text.size();
        return true;
    }
    bool number(u64& n,char delim) {
        auto [q,err] = std::from_chars(p,end,n);
        if(err!=std::errc{} || q==end || *q!=delim) return false;
        p=q+1;
        return true;
    }
    bool row(Row& x,int mode) {
        for(int k=0;k<109;++k) {
            if(k==47) { if(!literal("pool128,")) return false; }
            else if(k==48) {
                if(!literal(mode<0 ? "source," : mode==0 ? "hard," : "third,")) return false;
            } else if(k==1 && mode<0) {
                if(!literal("-1,")) return false;
            } else if(!number(x[k], k==108 ? '\n' : ',')) return false;
            else if((k<34 || k>41) && x[k]>UINT32_MAX) return false;
        }
        return mode<0 ? std::all_of(x.begin()+2,x.begin()+9,[](u64 n){return !n;}) :
                        x[1]==u64(mode);
    }
};

// See baseline/columns.json with the Python-attached digest columns removed.
bool valid(const Row& r,u64 key,u64 part,u64 start,u64 previous,u64 limit) {
    u64 t=r[74],d=r[75],births=r[90],n=r[92];
    return r[0]==key && r[46]==key && r[42]==2400 && r[49]==part && r[50]==start &&
           (!!previous == !!t) && t<=limit && (!n || t==limit) &&
           d>=t && d<=512*t && d==r[28] && n<=512 && n<=previous+births &&
           births<=d/2 && births==r[21]+r[22]+r[23] && r[55]==r[56] && r[59]==r[83];
}
}

extern "C" int scan(const char* bytes, std::size_t length, i64* out) {
    if(!bytes || length<68 || !out) return 1;
    const auto* meta=reinterpret_cast<const unsigned char*>(bytes);
    u64 seed=0;
    for(int i=0;i<4;++i) seed|=u64(meta[i])<<(8*i);
    if(!seed) return 2;
    std::fill_n(out,27,0);
    out[0]=i64(seed);
    Reader rd{bytes+68,bytes+length};
    Row r{};
    u64 t=0,n=256;
    for(int i=1;i<=24;++i) {
        if(!rd.row(r,-1) || !valid(r,seed,i,t,n,2400)) return 3;
        n=r[92];
        t+=r[74];
        out[17]+=r[75];
        if(i<=2) out[17+i]=n;
        if(i>21) { out[12]+=i64(r[86])-i64(r[87]); out[13]+=r[84]; }
        ++out[25];
        out[26]+=!r[74];
    }
    out[16]=t;
    if(!rd.literal("CENSUS,")) return 4;
    for(int k=1;k<=11;++k) {
        u64 v;
        if(!rd.number(v,k==11?'\n':',') || v>n) return 5;
        out[k]=v;
    }
    if(u64(out[1])!=n || out[5]<std::max({out[2],out[3],out[4]}) ||
       out[5]>out[2]+out[3]+out[4] || out[8]>std::min(out[6],out[7]) ||
       out[6]+out[7]-out[8]>out[4]) return 6;
    const bool source=std::any_of(meta+36,meta+68,[](unsigned char v){return v!=0;});
    if(source!=bool(n)) return 7;
    if(!n) {
        out[14]=out[15]=out[20]=out[21]=out[22]=-1;
        return rd.literal("EXTINCT\n") && rd.p==rd.end ? 0 : 8;
    }
    if(!rd.literal("READY\n") || t!=57600) return 9;
    out[14]=(3*out[5]>=out[1]);
    out[15]=(out[13] && 4*out[12]>=out[13]);
    for(int arm=0;arm<2;++arm) {
        u64 active=n, tick=t;
        for(int i=1;i<=4;++i) {
            if(!rd.row(r,8*arm) || !valid(r,seed,i,tick,active,3600)) return 10;
            if(r[2]!=u64(out[4]) || r[3]!=u64(out[6]) || r[4]!=u64(out[7]) ||
               r[5]!=u64(out[6]+out[7]-out[8]) || (!arm && r[82])) return 11;
            active=r[92];
            tick+=r[74];
            out[22]+=r[82];
            out[23]+=r[74];
            out[24]+=r[75];
            ++out[25];
            out[26]+=!r[74];
        }
        out[20+arm]=active;
    }
    return rd.p==rd.end ? 0 : 12;
}
