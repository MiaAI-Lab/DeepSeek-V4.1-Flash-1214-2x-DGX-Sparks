// Do kept KV rows survive in L2 between two layers of a group? Stand-alone device check for 0754 (TF_DSV41_KV_KEEP).
// Build: nvcc -O3 -std=c++17 -arch=sm_121 -I <patched TensorFold>/zig/kernels/cuda check_kv_keep.cu -o check_kv_keep
// Run it on one idle Spark: ./check_kv_keep [MB between two reads, default 134]. Exit 0: kept >= 70%, 1: not, 2: error.
// It launches the server's own kernel (kv_keep.cuh). Each line's load is timed alone, so hits are counted, not inferred.
#include "deepseek_v41/kv_keep.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

constexpr int K = 512, ROW = 584, LINE = 128, MAX_PROBES = 4096;
constexpr int POOL = 96 * 1024 / 2;                          // compressed rows of a 96K context, two tokens each

static void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(rc));
    std::exit(2);
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

// Every 16 bytes of [p, p + bytes) loaded once by the whole GPU, as a layer's weights are.
__global__ void stream_kernel(const uint4* p, size_t n, uint32_t* sink) {
    uint32_t s = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x9e3779b9u) atomicAdd(sink, 1u);
}

// The selected rows loaded as the attention does, 8 bytes a time.
__global__ void read_kernel(const uint8_t* rows, const int* tok, int n, uint32_t* sink) {
    uint64_t s = 0;
    const size_t words = size_t(n) * (ROW / 8);
    for (size_t w = size_t(blockIdx.x) * blockDim.x + threadIdx.x; w < words; w += size_t(gridDim.x) * blockDim.x) {
        s ^= reinterpret_cast<const uint64_t*>(rows + size_t(tok[w / (ROW / 8)]) * ROW)[w % (ROW / 8)];
    }
    if (s == 0x9e3779b97f4a7c15ull) atomicAdd(sink, 1u);
}

// One thread loads line at[i] alone and keeps the cycles until its value is there.
__global__ void probe_kernel(const uint8_t* rows, const uint32_t* at, int n, size_t bytes, uint32_t* cycles) {
    __shared__ uint32_t where[MAX_PROBES], took[MAX_PROBES];
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) where[i] = at[i];
    uint32_t carry = 0;
    // a line in each 2 MiB first, so a page walk after the stream is not taken for a miss
    for (size_t o = 0; o < bytes; o += size_t(2) << 20) carry += *reinterpret_cast<const volatile uint32_t*>(rows + o);
    for (int i = 0; i < n; ++i) {
        const uint32_t off = where[i] + (carry & 0u);
        const long long t0 = clock64();
        carry = *reinterpret_cast<const volatile uint32_t*>(rows + off);
        where[i] = carry;                                    // the store needs the value, so t1 is behind the load
        const long long t1 = clock64();
        took[i] = uint32_t(t1 - t0);
    }
    for (int i = 0; i < n; ++i) cycles[i] = took[i];
}

struct Bench {
    int rows, n, probes;
    size_t gap;
    Buffer<uint8_t> pool;
    Buffer<int> tok, cnt;
    Buffer<uint32_t> at, cycles, sink;
    Buffer<uint4> flood;

    Bench(int r, size_t gap_bytes, size_t flood_bytes, std::mt19937& gen)
        : rows(r), n(r * K), probes(0), gap(gap_bytes), pool(size_t(POOL) * ROW), tok(n), cnt(r), at(MAX_PROBES),
          cycles(MAX_PROBES), sink(1), flood(flood_bytes / 16) {
        check(cudaMemset(pool.p, 1, size_t(POOL) * ROW));
        check(cudaMemset(flood.p, 1, flood_bytes));
        check(cudaMemset(sink.p, 0, 4));
        std::vector<int> t(n);
        std::vector<uint32_t> lines;                         // offsets of the lines the entries' rows touch
        const uintptr_t base = reinterpret_cast<uintptr_t>(pool.p);
        std::vector<int> all(POOL);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), gen);           // no row twice: the most lines a window can keep
        for (int i = 0; i < n; ++i) {
            t[i] = all[i];                                   // TF_DSV41_KV_SPLIT=0: rows scattered over the pool
            const uintptr_t p = base + size_t(t[i]) * ROW;
            // the row's whole lines only: a border line may hold a neighbour's bytes, but is kept all the same
            for (uintptr_t a = (p + LINE - 1) / LINE * LINE; a + LINE <= p + ROW; a += LINE) lines.push_back(uint32_t(a - base));
        }
        check(cudaMemcpy(tok.p, t.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        const std::vector<int> full(r, K);
        check(cudaMemcpy(cnt.p, full.data(), r * sizeof(int), cudaMemcpyHostToDevice));
        std::shuffle(lines.begin(), lines.end(), gen);
        probes = std::min<int>(MAX_PROBES, int(lines.size()));
        check(cudaMemcpy(at.p, lines.data(), probes * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void stream(size_t from, size_t bytes) { stream_kernel<<<4096, 256>>>(flood.p + from / 16, bytes / 16, sink.p); }
    void read() { read_kernel<<<64, 256>>>(pool.p, tok.p, n, sink.p); }
    void keep(bool on) { dsv41_kv_keep<<<(n + 255) / 256, 256>>>(pool.p, tok.p, cnt.p, nullptr, nullptr, 0, rows, K, 0, ROW, POOL, on); }

    std::vector<uint32_t> probe() {
        probe_kernel<<<1, 32>>>(pool.p, at.p, probes, size_t(POOL) * ROW, cycles.p);
        std::vector<uint32_t> c(probes);
        check(cudaMemcpy(c.data(), cycles.p, probes * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaGetLastError());
        return c;
    }
};

static uint32_t median(std::vector<uint32_t> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

static double under(const std::vector<uint32_t>& v, uint32_t limit) {
    return 100.0 * double(std::count_if(v.begin(), v.end(), [&](uint32_t c) { return c < limit; })) / double(v.size());
}

int main(int argc, char** argv) {
    const size_t MB = 1000 * 1000, gap = size_t(argc > 1 ? std::atoi(argv[1]) : 134) * MB;
    const size_t clear = 512 * MB, flood = clear + gap;      // the clearing stream never touches the gap's bytes
    if (gap == 0) return 2;
    std::mt19937 gen(754);
    bool good = true;
    std::printf("rows  hit cy  miss cy |  plain  after  before  released   (%% of lines still in L2 after %zu MB)\n", gap / MB);
    for (int rows : {1, 3, 4, 8, 16}) {
        Bench b(rows, gap, flood, gen);
        // the two ends: everything just read, everything flushed
        b.stream(0, clear); b.read(); const uint32_t hit = median(b.probe());
        b.stream(0, clear); const uint32_t miss = median(b.probe());
        if (miss < hit + hit / 5) {
            std::fprintf(stderr, "a hit (%u cycles) and a miss (%u) are not told apart: no verdict\n", hit, miss);
            return 2;
        }
        const uint32_t limit = (hit + miss) / 2;
        double pct[4] = {0, 0, 0, 0};
        constexpr int rounds = 5;
        for (int k = 0; k < rounds; ++k) {
            // plain: today's program; after, before: the setting's two words; released: kept, then handed back
            b.stream(0, clear); b.read(); b.stream(clear, gap); pct[0] += under(b.probe(), limit);
            b.stream(0, clear); b.read(); b.keep(true); b.stream(clear, gap); pct[1] += under(b.probe(), limit); b.keep(false);
            b.stream(0, clear); b.keep(true); b.read(); b.stream(clear, gap); pct[2] += under(b.probe(), limit); b.keep(false);
            b.stream(0, clear); b.read(); b.keep(true); b.keep(false); b.stream(clear, gap); pct[3] += under(b.probe(), limit);
        }
        for (double& p : pct) p /= rounds;
        std::printf("%4d  %6u  %7u | %5.1f  %5.1f  %6.1f  %8.1f\n", rows, hit, miss, pct[0], pct[1], pct[2], pct[3]);
        if (rows <= 4 && std::max(pct[1], pct[2]) < 70.0) good = false;
    }
    std::puts(good ? "PASS: use the word with the higher share" : "KILL: under 70% of the kept lines survive");
    return good ? 0 : 1;
}
