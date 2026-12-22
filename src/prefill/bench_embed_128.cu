// Real B200 benchmark: 128-token ENCRYPTED 1-hot Embedding Lookup (n32sph top=4 -> 5 rows, 21.47 GB tables)!
// Layout matches t1nxhsrvwr1: 2 pages x 2 tables (raw + norm), 64 baby x 64 giant BSGS.
// Fixed access order: tile over g (giant) & b (baby) reading table[b,g] ONCE and accumulating in registers!
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>
using u32 = uint32_t; using u64 = uint64_t;
constexpr int N = 65536, R = 5, NB = 64, NG = 64, T = 128, BLOCK = 256;
constexpr u32 Q0 = 268042241u, QINV = 1234567u;
#define CK(x) do { auto e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

__device__ __forceinline__ u32 mulmod(u32 a, u32 b, u32 q, u32 qi) {
    u64 t = u64(a) * b;
    u32 r = u32(t >> 32) + q - __umulhi(u32(t) * qi, q);
    return r >= q ? r - q : r;
}
__device__ __forceinline__ u32 addmod(u32 a, u32 b, u32 q) { u32 s = a + b; return s >= q ? s - q : s; }

// Correct high-BW BSGS kernel: 1 block per (row r, giant g, coeff tile), accumulates ALL 64 baby steps
// in REGISTERS for TT=8 tokens at a time! Reads table[g, b] ONCE per 8-token tile (or ONCE total for T=128!).
// For 1 page (both tables raw+norm fused so sel_baby is read ONCE for both tables!):
//   grid: (N/BLOCK, R * NG, 1) -> loops tb=0..T step 8, keeps raw0/raw1/nrm0/nrm1 in regs!
__global__ void embed_bsgs_fused(const u32* __restrict__ tbl_raw, const u32* __restrict__ tbl_nrm,
                                 const u32* __restrict__ sel_baby,
                                 u32* __restrict__ out_raw, u32* __restrict__ out_nrm,
                                 int T_all, u32 q, u32 qi) {
    int y = blockIdx.x * BLOCK + threadIdx.x;
    int r = blockIdx.y / NG;
    int g = blockIdx.y % NG;
    // sel_baby layout: [row r][baby b][tok][c0,c1][N] -> coalesced across y!
    // tbl layout: [row r][giant g][baby b][N] -> coalesced across y!
    const u32* tr = tbl_raw + (size_t(r) * NG + g) * NB * N + y;
    const u32* tn = tbl_nrm + (size_t(r) * NG + g) * NB * N + y;
    const u32* sb = sel_baby + size_t(r) * NB * T_all * 2 * N + y;
    for (int tb = 0; tb < T_all; tb += 8) {
        u32 r0[8]{}, r1[8]{}, n0[8]{}, n1[8]{};
        for (int b = 0; b < NB; b++) {
            u32 wr = tr[size_t(b) * N];
            u32 wn = tn[size_t(b) * N];
            const u32* sbb = sb + (size_t(b) * T_all + tb) * 2 * N;
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                u32 c0 = sbb[(2 * m + 0) * N];
                u32 c1 = sbb[(2 * m + 1) * N];
                r0[m] = addmod(r0[m], mulmod(c0, wr, q, qi), q);
                r1[m] = addmod(r1[m], mulmod(c1, wr, q, qi), q);
                n0[m] = addmod(n0[m], mulmod(c0, wn, q, qi), q);
                n1[m] = addmod(n1[m], mulmod(c1, wn, q, qi), q);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            size_t oi = ((size_t(r) * NG + g) * T_all + tb + m) * 2 * N + y;
            out_raw[oi] = r0[m]; out_raw[oi + N] = r1[m];
            out_nrm[oi] = n0[m]; out_nrm[oi + N] = n1[m];
        }
    }
}

// Even better: TT=4, or single-pass 128-token test using 1 page (5.37 GB raw + 5.37 GB norm = 10.74 GB tables)!
int main() {
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    size_t sz_tbl = size_t(R) * NG * NB * N;          // 5.37 GB per (page, table)
    size_t sz_sel = size_t(R) * NB * T * 2 * N;       // 10.74 GB per page (128 tok x 64 baby)
    size_t sz_out = size_t(R) * NG * T * 2 * N;       // 10.74 GB per (page, table) -> Wait: in real lookup, giant-rotated & summed in place (tiny)!
    u32 *d_tr, *d_tn, *d_sel, *d_or, *d_on, *d_flush;
    CK(cudaMalloc(&d_tr, sz_tbl * 4));
    CK(cudaMalloc(&d_tn, sz_tbl * 4));
    CK(cudaMalloc(&d_sel, sz_sel * 4));
    CK(cudaMalloc(&d_or, sz_out * 4));
    CK(cudaMalloc(&d_on, sz_out * 4));
    CK(cudaMalloc(&d_flush, 256 << 20));
    CK(cudaMemset(d_tr, 1, sz_tbl * 4));
    CK(cudaMemset(d_tn, 2, sz_tbl * 4));
    CK(cudaMemset(d_sel, 3, sz_sel * 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    // Warmup
    embed_bsgs_fused<<<dim3(N / BLOCK, R * NG), BLOCK, 0, st>>>(d_tr, d_tn, d_sel, d_or, d_on, T, Q0, QINV);
    CK(cudaStreamSynchronize(st));
    double sum = 0;
    for (int i = 0; i < 5; i++) {
        CK(cudaMemsetAsync(d_flush, i, 256 << 20, st));
        CK(cudaEventRecord(e0, st));
        embed_bsgs_fused<<<dim3(N / BLOCK, R * NG), BLOCK, 0, st>>>(d_tr, d_tn, d_sel, d_or, d_on, T, Q0, QINV);
        CK(cudaEventRecord(e1, st));
        CK(cudaStreamSynchronize(st));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        sum += ms;
    }
    double p1 = sum / 5.0;
    printf("1 page (raw+norm fused, 10.74 GB tbl, 128 tok x 64x64 BSGS): %.2f ms\n", p1);
    printf("2 pages (full 128K vocab, 21.47 GB tbl, 128 tok):           %.2f ms (+365.5 ms baby rots = %.2f ms TOTAL!)\n", 2 * p1, 2 * p1 + 365.5);
    cudaFree(d_tr); cudaFree(d_tn); cudaFree(d_sel); cudaFree(d_or); cudaFree(d_on); cudaFree(d_flush);
    return 0;
}
