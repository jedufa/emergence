// Exercise internal arithmetic without exposing a production testing ABI.
#include "stable_gru_v1.cpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

namespace rec = eiel::native::recurrent_v1;

int main() {
    std::mt19937 rng(3691461);
    std::uniform_real_distribution<float> near_origin(-10.0F, 10.0F);
    for (int k = 0; k < 2000000; ++k) {
        float v = near_origin(rng);
        if (k % 2 == 1) {
            const std::uint32_t bits = rng();
            std::memcpy(&v, &bits, sizeof(v));
            if (!std::isfinite(v)) v = 0.0F;
        }
        const float expected_t = static_cast<float>(std::tanh(static_cast<double>(v)));
        // Reference retains the intermediate float32 rounding at exp.
        const float expected_s = 1.0F / (1.0F + static_cast<float>(std::exp(-static_cast<double>(v))));
        const float t = rec::recurrent_tanh(v);
        const float s = rec::sigmoid_f32(v);
        if ((t != expected_t && std::nextafter(t, expected_t) != expected_t)
            || (s != expected_s && std::nextafter(s, expected_s) != expected_s)) {
            std::fprintf(stderr, "activation discrepancy for input %a\n", static_cast<double>(v));
            return 1;
        }
    }
}
