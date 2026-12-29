#include "upbringing.hpp"

int main(int argc,char** argv) {
    return develop(argc,argv,[](Arena& original,Census& w,unsigned seed,const std::string& root) {
        const auto stats=gate::stats;
        static_assert(kStateBytes%8==0);
        std::vector<std::uint64_t> donor(kStateBytes/8);
        for (int i=0;i<3;++i) {
            assert(std::fread(donor.data(),kStateBytes,1,stdin)==1);
            auto copy=std::make_unique<Arena>(original);
            auto& z=*copy;
            auto* header=z.w.header();
            for (int k:{kWorldUid,kNextAbsoluteTick,kTicksCompleted,kRngKey,kRngEpoch})
                assert(header[k]==donor[k]);
            for (int k:{kPatchCounter,kWdlCounter,kJungleCounter,kEedCounter,
                        kWdlDueCount,kJungleActiveCount,kEedPendingCount}) header[k]=donor[k];
            const auto* bytes=reinterpret_cast<const std::uint8_t*>(donor.data());
            assert(std::equal(bytes+kTerrainOffset,bytes+kJungleOffset,z.w.row+kTerrainOffset));
            std::copy(bytes+kResourceOffset,bytes+kPositionOffset,z.w.row+kResourceOffset);
            const auto path=root+std::to_string(i)+"-";
            keep_state(z,path+"cross");
            for (auto test:{front,remap}) {
                gate::stats=stats;
                test_copy(z,w,seed,test,path);
            }
        }
        assert(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    });
}
