#include "stream.hpp"

int main() {
    using namespace stream;
    int seed, kind, threshold, lag, gain, rate, risk, ticks, test, arm;
    while (std::cin >> seed >> kind >> threshold >> lag >> gain >> rate >> risk >> ticks >> test >> arm) {
        State train(seed, threshold);
        train.decay = kind / 1000;
        const int design = kind % 1000;
        train.rare_sign = design == 10;
        train.layered = design == 200;
        train.burst = train.layered ? 3 : (design >= 20 ? design / 10 : 0);
        train.vary(kind % 10);
        train.begin(arm == supplied);
        if (risk <= 1024) {
            train.advance(ticks, {lag, risk, gain, arm < evolve ? 0 : rate}, Mode(arm));
        } else if (risk >= 1200) {
            assert(ticks % 6 == 0 && risk <= 1204);
            int ramps[][6] = {{32,64,96,128,192,320}, {0,64,96,128,192,320},
                              {32,96,128,160,192,320}, {48,96,96,128,160,192},
                              {32,96,128,160,192,320}};
            for (int j = 0; j < 6; ++j) {
                const int mu = risk == 1204 ? rate : (j < 2 ? rate : (j < 4 ? rate/4 : rate/8));
                train.advance(ticks/6, {lag, ramps[risk-1200][j], gain, arm < evolve ? 0 : mu},
                              Mode(arm));
            }
        } else {
            // Development schedules. Equal total tick budgets within each scan.
            const int quarter = ticks / 4;
            int stage[][4] = {{0, 64, 128, 256}, {0, 96, 256, 512}, {32, 96, 128, 192},
                              {0, 48, 96, 128}, {0, 96, 128, 256}, {0, 160, 320, 512}};
            assert(risk >= 1100 && risk <= 1105 && quarter * 4 == ticks);
            for (int j = 0; j < 4; ++j) {
                const int d = risk >= 1104 && j < 2 ? 1 : lag;
                const int mu = j < 2 ? rate : rate / 4;
                train.advance(quarter, {d, stage[risk-1100][j], gain, arm < evolve ? 0 : mu},
                              Mode(arm));
            }
        }
        for (Mode mode : {Mode(arm), cut, scramble}) {
            if (mode != arm && arm != evolve) continue;
            State next = train;
            next.begin();
            next.advance(test, {lag, 1024, gain, 0}, mode);
            std::cout << seed << ',' << kind << ',' << threshold << ',' << lag << ',' << gain << ',' << rate << ',' << risk
                      << ',' << ticks << ',' << test << ',' << arm << ',' << mode;
            train.report();
            next.report();
            std::cout << '\n';
        }
    }
}
