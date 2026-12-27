#include "cell.hpp"

namespace {
using namespace memory;
struct TrialRun {
    unsigned seed,host;
    Config cfg;
    int training,challenge,period,mu,gain,steps,cut;
    void play() const {
        auto src=std::make_unique<State>(seed,Env{1,1,1,gain});
        if (cut!=32) {
            assert(cut>=8 && cut%8==0 && cut<=128);
            auto* p=field<std::int8_t>(src->w.row,kPolicyAllelesOffset);
            for (int j=0;j<kCapacity;++j) if (src->w.alive(j)) {
                for (int h:{0,1}) p[policy_allele_index(h,5,j)]=std::int8_t(cut/8-16);
                express_genome(src->w.row,j);
            }
        }
        auto report=[&](State& z, Run& r,std::string name) {
            std::cout << seed << ',' << host;
            for (auto x:{n,cfg.bound,cfg.offset,cfg.bias,cfg.readout,cfg.scale,cfg.wide,
                         training,challenge,period,mu,gain,steps,cut}) std::cout << ',' << x;
#ifdef EXPLORE_LINKS
            std::cout << ',' << cfg.topology << ',' << cfg.binary << ',' << cfg.threshold;
#endif
            std::cout << ',' << name;
            r.q.emit(z);
        };
        Run r(cfg);
        WorldRisk landscape(seed,period);
        for (int k=1;k<=6;++k) {
            r.play(*src,landscape,steps,training,mu,31);
            report(*src,r,std::to_string(k));
        }
        auto garden=transplant(*src,host,entire);
        auto test=[&](std::string name,Change op) {
            auto z=std::make_unique<State>(*garden);
            Run a(cfg);
            a.play(*z,WorldRisk(host,period),3600,challenge,0,31,op,op==normal);
            report(*z,a,name);
        };
        test("own",normal);
        test("cut",disconnect);
        test("repeat",duplicate);
        test("blind",mute);
    }
};
}
int main() {
    TrialRun q{};
    auto& c=q.cfg;
    if (!(std::cin>>q.seed>>q.host>>c.bound>>c.offset>>c.bias>>c.readout>>c.scale>>c.wide
        >>q.training>>q.challenge>>q.period>>q.mu>>q.gain>>q.steps>>q.cut)) return 2;
#ifdef EXPLORE_LINKS
    if (!(std::cin>>c.topology>>c.binary>>c.threshold)) return 2;
#endif
    q.play();
    return std::cout.flush() ? 0 : 1;
}
