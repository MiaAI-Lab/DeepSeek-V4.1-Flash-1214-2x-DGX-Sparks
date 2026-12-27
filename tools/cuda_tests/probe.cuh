// Host utilities shared by the SM121 differential tests.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

inline void ck(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}

template <typename T>
struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        ck(cudaMemcpy(p, src.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { ck(cudaFree(p)); }

    void clear(int byte = 0) { ck(cudaMemset(p, byte, n * sizeof(T))); }
    std::vector<T> read() const {
        std::vector<T> dst(n);
        ck(cudaMemcpy(dst.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
    void check(const char* label, const std::vector<T>& ref) const {
        const auto got = read();
        if (got.size() != ref.size()) std::abort();
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&ref[i], &got[i], sizeof(T))) {
                std::fprintf(stderr, "Mismatch in %s element %zu, got %.10g expected %.10g\n",
                             label, i, double(got[i]), double(ref[i]));
                std::exit(1);
            }
        }
    }
};

// Per-launch time for a warmed, identical input. Reverse order every pair.
template <typename Fn>
void time_pair(Fn run, int launches) {
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&end));
    for (int i = 0; i < 8; ++i) run(i % 2);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    std::vector<float> us[2];
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 2; ++j) {
        const int mode = j ^ (i & 1);
        ck(cudaEventRecord(start));
        for (int k = 0; k < launches; ++k) run(mode);
        ck(cudaGetLastError());
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        float ms;
        ck(cudaEventElapsedTime(&ms, start, end));
        us[mode].push_back(1000 * ms / launches);
    }
    ck(cudaEventDestroy(end));
    ck(cudaEventDestroy(start));
    for (auto& x : us) std::sort(x.begin(), x.end());
    std::printf(" control_us=%.3f candidate_us=%.3f\n",
                (us[0][4] + us[0][5]) / 2, (us[1][4] + us[1][5]) / 2);
}
