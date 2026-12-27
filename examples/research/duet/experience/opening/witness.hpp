// Read-only observer for branchless replay. Does not participate in mate choice.
#pragma once
#include <sstream>

namespace {
struct Witness {
    std::FILE* out{};
    bool unit{},deep{},third[2]{},limited[2]{};

    void save(const Arena& z,int j,const char* event,int factual=-1,int short_choice=-1,
              int third_choice=-1,int intake=0) const {
        const auto* row=z.w.row;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        const auto next=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick];
        // At birth the kernel has advanced its clock. At choice it has not.
        const auto step=next+(factual>=0);
        const auto p=field<std::uint64_t>(row,kParentAIdOffset)[j];
        const auto q=field<std::uint64_t>(row,kParentBIdOffset)[j];
        std::ostringstream line;
        line<<event<<','<<step<<','<<field<std::uint64_t>(row,kAgentIdOffset)[j]
            <<','<<p<<','<<q<<','<<net.size()<<','<<net.depth()
            <<','<<factual<<','<<short_choice<<','<<third_choice;
        for (int lag:{1,2,3}) line<<','<<(h.age>=lag ? h.back(lag) : -1);
        line<<','<<field<std::uint16_t>(row,kPositionOffset)[j]<<','<<intake<<'\n';
        const auto text=line.str();
        if (std::fwrite(text.data(),1,text.size(),out)!=text.size()) std::abort();
    }

    void newborn(const Arena& z,int j) {
        const auto& net=z.net[j];
        if (!unit && net.size()) {
            save(z,j,"unit");
            unit=true;
        }
        if (!deep && net.size()>=3 && net.depth()>=3) {
            save(z,j,"deep");
            deep=true;
        }
    }

    void choice(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,int intake) {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        if (net.size()<3 || h.age<3) return;
        const bool hard=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]>=57600;
        if (third[hard] && limited[hard]) return;
        int v[128],score[kActions];
        auto alternative=[&](bool only) {
            if (only) h.replay(net,limit,v,128,3,h.back(2));
            else h.replay(net,limit,v,2,0,0,true);
            net.scores(v,z.env.gain,score);
            return controller_action(row,j,memory::mask,key,0,score);
        };
        const int two=alternative(false),three=alternative(true);
        if (!limited[hard] && two!=action) {
            save(z,j,hard ? "hard_short" : "source_short",action,two,three,intake);
            limited[hard]=true;
        }
        if (!third[hard] && three!=action) {
            save(z,j,hard ? "hard_third" : "source_third",action,two,three,intake);
            third[hard]=true;
        }
    }
};
}
