#include "schedule.hpp"

int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b)) return 2;
    for (const auto& schedule : schedules) {
        auto fresh=s.train(schedule);
        s.test(*fresh,schedule,"flux",0);
    }
    return std::cout.flush() ? 0 : 1;
}
