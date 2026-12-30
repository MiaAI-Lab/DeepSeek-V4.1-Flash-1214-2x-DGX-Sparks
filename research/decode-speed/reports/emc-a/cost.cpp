// Time of one coupled row on this machine's CPU: the device rule (sampling_emc.cuh) as host C++, from candidates to token.
// g++ -std=c++17 -O2 -ffp-contract=off cost.cpp ../zig/src/families/deepseek_v41/draft/emc_host.cpp -o /tmp/emc-cost && /tmp/emc-cost
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" int tf_emc_couple(const float* g, int W, int n, int k, int r, const unsigned long long* keys, int stride, int draft,
                             int today, int top_k, double temp, double top_p, unsigned long long seed, unsigned long long pos);

static unsigned long long key(float v, unsigned id) {
    unsigned b;
    std::memcpy(&b, &v, 4);
    return ((unsigned long long)((b & 0x80000000u) ? ~b : (b | 0x80000000u)) << 32) | (0xFFFFFFFFull - id);
}

int main() {
    std::mt19937_64 rng(1);
    std::normal_distribution<double> z;
    for (int top_k : {20, 64}) {
        const int k = top_k + 8, V = 2000, cases = 200;
        std::vector<float> g((size_t)cases * 2 * 2 * k);
        std::vector<unsigned long long> keys((size_t)cases * 128);
        std::vector<int> d(cases), t(cases);
        for (int c = 0; c < cases; ++c) for (int w = 0; w < 2; ++w) {
            std::vector<unsigned long long> p(V), q(V);
            for (int i = 0; i < V; ++i) {
                const double x = -1.4 * std::log(1 + (i * 37) % V) + 0.4 * z(rng);
                const unsigned id = w * V + i;
                p[i] = key((float)x, id);
                q[i] = key((float)(x + 0.8 * z(rng)), id);
            }
            std::sort(p.rbegin(), p.rend());
            std::sort(q.rbegin(), q.rend());
            for (int j = 0; j < k; ++j) {
                const unsigned hi = p[j] >> 32, bits = (hi & 0x80000000u) ? (hi & 0x7FFFFFFFu) : ~hi, id = 0xFFFFFFFFu - (unsigned)p[j];
                std::memcpy(&g[((size_t)c * 2 + w) * 2 * k + j], &bits, 4);
                std::memcpy(&g[((size_t)c * 2 + w) * 2 * k + k + j], &id, 4);
            }
            std::copy(q.begin(), q.begin() + 64, keys.begin() + c * 128 + w * 64);
            if (w == 0) { d[c] = (int)(0xFFFFFFFFu - (unsigned)q[1]); t[c] = (int)(0xFFFFFFFFu - (unsigned)p[0]); }
        }
        long sum = 0;
        const int reps = 200;
        const auto a = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) for (int c = 0; c < cases; ++c)
            sum += tf_emc_couple(&g[(size_t)c * 4 * k], 2, 1, k, 0, &keys[c * 128], 64, d[c], t[c], top_k, 1.0, 1.0, 7, r);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (reps * cases);
        std::printf("top_k %d: %.2f us a row (checksum %ld)\n", top_k, us, sum);
    }
}
