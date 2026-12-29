#include "upbringing.hpp"

int main(int argc,char** argv) {
    return develop(argc,argv,[](Arena& z,Census& w,unsigned seed,const std::string& root) {
        const auto original=gate::stats;
        for (auto test:{fixed,front,remap}) {
            gate::stats=original;
            test_copy(z,w,seed,test,root);
        }
    });
}
