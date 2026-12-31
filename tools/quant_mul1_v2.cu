// Circular 2-pass Beam-64 CUDA EXL3 mul1 trellis quantizer for DS_HEAD sidecars.
// Inspired by WARMIND (https://github.com/jcartu/WARMIND, Joshua Cartu / @jcartu, MIT)
// and ExLlamaV3 (https://github.com/turboderp-org/exllamav3, MIT); clean-room implementation.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ float decode_mul1(uint32_t s) {
    uint32_t x = (s & 0xffffu) * 0x83DCD12Du;
    uint32_t h = __dp4a(x, 0x01010101u, 0x6400u);
    half hv = __ushort_as_half((uint16_t)(h & 0xffffu));
    half r = __hfma(hv, __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
    return __half2float(r);
}

template <int K2>
__device__ __forceinline__ constexpr int se(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

template <int K2>
__device__ __forceinline__ void step_sort_select(
    int tid, int B,
    float* cand_cost, uint16_t* cand_state, uint8_t* cand_prev, uint8_t* cand_sym) {
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = tid; pair < 128; pair += B) {
                int pos = 2 * pair - (pair & (stride - 1));
                int partner = pos ^ stride;
                bool asc = ((pos & size) == 0);
                float c1 = cand_cost[pos], c2 = cand_cost[partner];
                if ((c1 > c2) == asc) {
                    cand_cost[pos] = c2; cand_cost[partner] = c1;
                    uint16_t s1 = cand_state[pos]; cand_state[pos] = cand_state[partner]; cand_state[partner] = s1;
                    uint8_t p1 = cand_prev[pos]; cand_prev[pos] = cand_prev[partner]; cand_prev[partner] = p1;
                    uint8_t y1 = cand_sym[pos]; cand_sym[pos] = cand_sym[partner]; cand_sym[partner] = y1;
                }
            }
            __syncthreads();
        }
    }
}

// Tail-biting exact circular 2-pass Beam-64 Viterbi for MUL1 EXL3 tiles
template <int K2>
__global__ void quant_mul1_beam64(const float* __restrict__ target_tiles,
                                  uint32_t* __restrict__ out_words,
                                  int num_tiles) {
    constexpr int B = 64;
    constexpr int TW = 4 * K2;
    constexpr int TOTAL_BITS = 128 * K2;
    constexpr int MAX_C = (K2 == 6) ? 8 : 16;
    constexpr int TAIL_FIX = 5; // last 5 steps (>= 16 bits for K2>=6) define exact wrap state for p=0

    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    const int tid = threadIdx.x;

    const float* tgt = target_tiles + (size_t)tile_idx * 256;

    __shared__ float beam_cost[B];
    __shared__ uint16_t beam_state[B];
    __shared__ uint8_t back_prev[256][B];
    __shared__ uint8_t back_sym[256][B];
    __shared__ float cand_cost[256];
    __shared__ uint16_t cand_state[256];
    __shared__ uint8_t cand_prev[256];
    __shared__ uint8_t cand_sym[256];
    __shared__ uint8_t fixed_tail[TAIL_FIX];
    __shared__ uint16_t wrap_state;

    // --- Pass 1: find optimal tail symbols [256-TAIL_FIX .. 255] ---
    beam_state[tid] = (uint16_t)(tid * 1024);
    beam_cost[tid] = 0.0f;
    __syncthreads();

    for (int p = 0; p < 256; ++p) {
        const int shift = (p == 0) ? (se<K2>(0) + TOTAL_BITS - se<K2>(255)) : (se<K2>(p) - se<K2>(p - 1));
        const int n_sym = 1 << shift;
        const float tv = tgt[p];
        const float base_c = beam_cost[tid];
        const uint32_t prev_s = beam_state[tid];

        float bc[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        uint16_t bs[4] = {0, 0, 0, 0};
        uint8_t bsym[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int sym = 0; sym < MAX_C; ++sym) {
            if (sym >= n_sym) break;
            uint32_t ns = ((prev_s << shift) | (uint32_t)sym) & 0xffffu;
            float diff = decode_mul1(ns) - tv;
            float c = base_c + diff * diff;
            if (c < bc[3]) {
                int pos = 3;
                while (pos > 0 && c < bc[pos - 1]) {
                    bc[pos] = bc[pos - 1]; bs[pos] = bs[pos - 1]; bsym[pos] = bsym[pos - 1];
                    pos--;
                }
                bc[pos] = c; bs[pos] = (uint16_t)ns; bsym[pos] = (uint8_t)sym;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = tid * 4 + k;
            cand_cost[idx] = bc[k]; cand_state[idx] = bs[k];
            cand_prev[idx] = (uint8_t)tid; cand_sym[idx] = bsym[k];
        }
        __syncthreads();
        step_sort_select<K2>(tid, B, cand_cost, cand_state, cand_prev, cand_sym);
        float cmin = cand_cost[0];
        beam_cost[tid] = cand_cost[tid] - cmin;
        beam_state[tid] = cand_state[tid];
        back_prev[p][tid] = cand_prev[tid];
        back_sym[p][tid] = cand_sym[tid];
        __syncthreads();
    }

    if (tid == 0) {
        int cur = 0;
        wrap_state = beam_state[0];
        for (int p = 255; p >= 256 - TAIL_FIX; --p) {
            fixed_tail[p - (256 - TAIL_FIX)] = back_sym[p][cur];
            cur = back_prev[p][cur];
        }
    }
    __syncthreads();

    // --- Pass 2: start from exact wrap_state, run p=0..255-TAIL_FIX freely, then force fixed_tail! ---
    // At p=0 only slot 0 is active (exact wrap_state)
    beam_state[tid] = wrap_state;
    beam_cost[tid] = (tid == 0) ? 0.0f : 1e20f;
    __syncthreads();

    for (int p = 0; p < 256 - TAIL_FIX; ++p) {
        const int shift = (p == 0) ? (se<K2>(0) + TOTAL_BITS - se<K2>(255)) : (se<K2>(p) - se<K2>(p - 1));
        const int n_sym = 1 << shift;
        const float tv = tgt[p];
        const float base_c = beam_cost[tid];
        const uint32_t prev_s = beam_state[tid];

        float bc[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        uint16_t bs[4] = {0, 0, 0, 0};
        uint8_t bsym[4] = {0, 0, 0, 0};
        if (base_c < 1e19f) {
            #pragma unroll
            for (int sym = 0; sym < MAX_C; ++sym) {
                if (sym >= n_sym) break;
                uint32_t ns = ((prev_s << shift) | (uint32_t)sym) & 0xffffu;
                float diff = decode_mul1(ns) - tv;
                float c = base_c + diff * diff;
                if (c < bc[3]) {
                    int pos = 3;
                    while (pos > 0 && c < bc[pos - 1]) {
                        bc[pos] = bc[pos - 1]; bs[pos] = bs[pos - 1]; bsym[pos] = bsym[pos - 1];
                        pos--;
                    }
                    bc[pos] = c; bs[pos] = (uint16_t)ns; bsym[pos] = (uint8_t)sym;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = tid * 4 + k;
            cand_cost[idx] = bc[k]; cand_state[idx] = bs[k];
            cand_prev[idx] = (uint8_t)tid; cand_sym[idx] = bsym[k];
        }
        __syncthreads();
        step_sort_select<K2>(tid, B, cand_cost, cand_state, cand_prev, cand_sym);
        float cmin = cand_cost[0];
        beam_cost[tid] = cand_cost[tid] - cmin;
        beam_state[tid] = cand_state[tid];
        back_prev[p][tid] = cand_prev[tid];
        back_sym[p][tid] = cand_sym[tid];
        __syncthreads();
    }

    // Score forced tail on all 64 surviving beam states so we pick the beam that transitions smoothly into fixed_tail!
    {
        float c = beam_cost[tid];
        uint32_t s = beam_state[tid];
        for (int k = 0; k < TAIL_FIX; ++k) {
            int p = 256 - TAIL_FIX + k;
            int shift = se<K2>(p) - se<K2>(p - 1);
            s = ((s << shift) | (uint32_t)fixed_tail[k]) & 0xffffu;
            float diff = decode_mul1(s) - tgt[p];
            c += diff * diff;
        }
        beam_cost[tid] = c;
    }
    __syncthreads();

    if (tid == 0) {
        int best_cur = 0;
        float best_c = beam_cost[0];
        for (int i = 1; i < B; ++i) {
            if (beam_cost[i] < best_c) { best_c = beam_cost[i]; best_cur = i; }
        }
        uint8_t syms[256];
        for (int k = 0; k < TAIL_FIX; ++k) syms[256 - TAIL_FIX + k] = fixed_tail[k];
        int cur = best_cur;
        for (int p = 255 - TAIL_FIX; p >= 0; --p) {
            syms[p] = back_sym[p][cur];
            cur = back_prev[p][cur];
        }
        uint32_t words[TW];
        for (int i = 0; i < TW; ++i) words[i] = 0u;
        for (int p = 0; p < 256; ++p) {
            const int end_bit = se<K2>(p);
            const int shift = (p == 0) ? (se<K2>(0) + TOTAL_BITS - se<K2>(255)) : (se<K2>(p) - se<K2>(p - 1));
            const int start_bit = (end_bit - shift + TOTAL_BITS) % TOTAL_BITS;
            uint32_t sym = syms[p];
            for (int b = 0; b < shift; ++b) {
                int bit_pos = (start_bit + b) % TOTAL_BITS;
                uint32_t bit = (sym >> (shift - 1 - b)) & 1u;
                int widx = bit_pos >> 5;
                int boff = 31 - (bit_pos & 31);
                words[widx] |= (bit << boff);
            }
        }
        uint32_t* dst = out_words + (size_t)tile_idx * TW;
        for (int i = 0; i < TW; ++i) dst[i] = words[i];
    }
}

extern "C" void launch_quant_mul1(int k2, const float* target_tiles, uint32_t* out_words, int num_tiles) {
    if (k2 == 8) quant_mul1_beam64<8><<<num_tiles, 64>>>(target_tiles, out_words, num_tiles);
    else if (k2 == 7) quant_mul1_beam64<7><<<num_tiles, 64>>>(target_tiles, out_words, num_tiles);
    else if (k2 == 6) quant_mul1_beam64<6><<<num_tiles, 64>>>(target_tiles, out_words, num_tiles);
}

extern "C" int launch_quant_mul1_checked(int k2, const float* target_tiles, uint32_t* out_words, int num_tiles, void* stream_ptr) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (num_tiles <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (k2 == 8) quant_mul1_beam64<8><<<num_tiles, 64, 0, stream>>>(target_tiles, out_words, num_tiles);
    else if (k2 == 7) quant_mul1_beam64<7><<<num_tiles, 64, 0, stream>>>(target_tiles, out_words, num_tiles);
    else if (k2 == 6) quant_mul1_beam64<6><<<num_tiles, 64, 0, stream>>>(target_tiles, out_words, num_tiles);
    else return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaGetLastError());
}
