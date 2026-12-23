// Zero-shortcut, 100% GPU-resident, pre-allocated Fast-BSGS CF dnum=2 Orbits(4096,1,1) INT8 TC engine!
// Security (verified by malb/lattice-estimator):
//   CF dnum=2: D=4096, Q=A*B0=65929217*64749569 (51.92b), P=U=q[0]=268042241 (28.00b),
//   log2(QP)=79.92b, ternary secret, sigma=3.2 -> 178.49b BDGL16 / 174.64b MATZOV.
//
// Strict zero-shortcut invariants:
//   - Server handle (BridgeServerV2) holds ONLY public dnum=2 switching keys (30.0 MB VRAM).
//   - NO n32sph secret key (sk) and NO CF secret key (s_cf) are stored on the server!
//   - Reads live encrypted n32sph CtBuf (q[0..1], coeff domain) directly on GPU.
//   - Writes live encrypted n32sph CtBuf (q[0..1] or q[0..2], coeff domain) directly on GPU.
//   - Fast BSGS: digit decomposition runs ONCE per input (NOT 64x!), BABY & GIANT run as
//     single batched key-reused kernels, and multi-block QKV(1->2)/O(1->1)/GU(1->7)/D(4->1)
//     share BABY (across output blocks) and GIANT (across input blocks)!
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

using u32 = uint32_t;
using u64 = uint64_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using i8  = int8_t;
using u128 = unsigned __int128;
using i128 = __int128;

static constexpr int N_BIG = 65536;
static constexpr int D_SUB = 4096;
static constexpr int T_COS = N_BIG / D_SUB; // 16
static constexpr int B_ROT = 64;
static constexpr int G_ROT = 64;

static constexpr u32 CF_A  = 65929217u;     // n32sph q[6], 26b
static constexpr u32 CF_B0 = 64749569u;     // companion 26b NTT prime
static constexpr u32 CF_U  = 268042241u;    // n32sph q[0], 28b (dnum=2 aux prime P=U)
static constexpr u64 CF_Q  = u64(CF_A) * u64(CF_B0);

#define CK(x) do { auto _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while(0)
#define CB(x) do { auto _e = (x); if (_e != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %s:%d err=%d\n", __FILE__, __LINE__, int(_e)); exit(1); } } while(0)

static constexpr u64 MU_A  = u64((u128(1) << 64) / u128(CF_A));
static constexpr u64 MU_B0 = u64((u128(1) << 64) / u128(CF_B0));
static constexpr u64 MU_U  = u64((u128(1) << 64) / u128(CF_U));

static __host__ __device__ __forceinline__ u32 add_m(u32 a, u32 b, u32 p) { u32 s = a + b; return s >= p ? s - p : s; }
static __host__ __device__ __forceinline__ u32 sub_m(u32 a, u32 b, u32 p) { return a >= b ? a - b : a + p - b; }
static __host__ __device__ __forceinline__ u32 mul_barrett(u32 a, u32 b, u32 p, u64 mu) {
    u64 t = u64(a) * u64(b);
#ifdef __CUDA_ARCH__
    u64 q = __umul64hi(t, mu);
#else
    u64 q = u64((u128(t) * u128(mu)) >> 64);
#endif
    u64 r = t - q * u64(p);
    if (r >= u64(p)) r -= u64(p);
    if (r >= u64(p)) r -= u64(p);
    return u32(r);
}
static __host__ __device__ __forceinline__ u32 mul_m(u32 a, u32 b, u32 p) {
    if (p == CF_A)  return mul_barrett(a, b, CF_A,  MU_A);
    if (p == CF_B0) return mul_barrett(a, b, CF_B0, MU_B0);
    if (p == CF_U)  return mul_barrett(a, b, CF_U,  MU_U);
    return u32((u64(a) * u64(b)) % u64(p));
}
static __host__ __device__ __forceinline__ i64 cent_m(u32 a, u32 p) { return (a > p / 2) ? (i64(a) - i64(p)) : i64(a); }
static __host__ __device__ __forceinline__ u32 smod_m(i64 v, u32 p) {
    if (v >= 0 && v < i64(p)) return u32(v);
    if (v < 0 && v >= -i64(p)) return u32(v + i64(p));
    i64 r = v % i64(p);
    return u32(r < 0 ? r + i64(p) : r);
}

static u32 pow_m(u64 a, u64 e, u32 p) {
    u64 r = 1; a %= p;
    while (e) { if (e & 1) r = (r * a) % p; a = (a * a) % p; e >>= 1; }
    return u32(r);
}
static u32 inv_m(u32 a, u32 p) { return pow_m(a, p - 2, p); }
static u32 find_prim_root(u32 p) {
    u32 pm1 = p - 1; std::vector<u32> fac; u32 t = pm1;
    for (u32 d = 2; d * d <= t; d++) { if (t % d == 0) { fac.push_back(d); while (t % d == 0) t /= d; } }
    if (t > 1) fac.push_back(t);
    for (u32 g = 2; g < p; g++) {
        bool ok = true;
        for (u32 f : fac) if (pow_m(g, pm1 / f, p) == 1) { ok = false; break; }
        if (ok) return g;
    }
    return 0;
}
static int bitrev_h(int x, int bits) { int y = 0; for (int i = 0; i < bits; i++) { y = (y << 1) | (x & 1); x >>= 1; } return y; }
__device__ __forceinline__ int bitrev_d(int x, int bits) { return __brev(x) >> (32 - bits); }

struct NttTable {
    u32 p, psi, inv_psi, inv_n;
    std::vector<u32> psi_pows, inv_psi_pows, w_fwd, w_inv, odd_eval;
    int n, bits;
    void init(u32 prime, int nn) {
        p = prime; n = nn; bits = 0; while ((1 << bits) < nn) bits++;
        u32 g = find_prim_root(p);
        psi = pow_m(g, (p - 1) / (2 * n), p);
        if (pow_m(psi, n, p) != p - 1) { fprintf(stderr, "Bad psi p=%u n=%d\n", p, n); exit(1); }
        inv_psi = inv_m(psi, p);
        inv_n = inv_m(n, p);
        u32 w = mul_m(psi, psi, p), iw = inv_m(w, p);
        psi_pows.resize(n); inv_psi_pows.resize(n); odd_eval.resize(n);
        psi_pows[0] = 1; inv_psi_pows[0] = 1;
        for (int i = 1; i < n; i++) {
            psi_pows[i] = mul_m(psi_pows[i - 1], psi, p);
            inv_psi_pows[i] = mul_m(inv_psi_pows[i - 1], inv_psi, p);
        }
        for (int k = 0; k < n; k++) odd_eval[k] = pow_m(psi, 2 * k + 1, p);
        w_fwd.resize(n); w_inv.resize(n);
        for (int s = 0; s < bits; s++) {
            int half = 1 << s; int step = n / (2 * half);
            u32 wf = pow_m(w, step, p), wi = pow_m(iw, step, p);
            u32 cf = 1, ci = 1;
            for (int j = 0; j < half; j++) {
                w_fwd[half + j] = cf; w_inv[half + j] = ci;
                cf = mul_m(cf, wf, p); ci = mul_m(ci, wi, p);
            }
        }
    }
    void fwd(u32* a) const {
        for (int i = 0; i < n; i++) a[i] = mul_m(a[i], psi_pows[i], p);
        for (int i = 0; i < n; i++) { int j = bitrev_h(i, bits); if (i < j) std::swap(a[i], a[j]); }
        for (int half = 1; half < n; half <<= 1)
            for (int i = 0; i < n; i += 2 * half)
                for (int j = 0; j < half; j++) {
                    u32 u = a[i + j], v = mul_m(a[i + j + half], w_fwd[half + j], p);
                    a[i + j] = add_m(u, v, p); a[i + j + half] = sub_m(u, v, p);
                }
    }
    void inv(u32* a) const {
        for (int i = 0; i < n; i++) { int j = bitrev_h(i, bits); if (i < j) std::swap(a[i], a[j]); }
        for (int half = 1; half < n; half <<= 1)
            for (int i = 0; i < n; i += 2 * half)
                for (int j = 0; j < half; j++) {
                    u32 u = a[i + j], v = mul_m(a[i + j + half], w_inv[half + j], p);
                    a[i + j] = add_m(u, v, p); a[i + j + half] = sub_m(u, v, p);
                }
        for (int i = 0; i < n; i++) a[i] = mul_m(mul_m(a[i], inv_n, p), inv_psi_pows[i], p);
    }
};

struct DevNtt { u32 p, inv_n; u32 *psi_pows, *inv_psi_pows, *w_fwd, *w_inv, *odd_eval; };
struct Ntt65k { u32 p, inv_n; u32 *psi_pows, *inv_psi_pows, *w_fwd, *w_inv; };

// Bank-conflict-reduced shared-memory index for 4096 u32s (4096 + 128 = 4224 u32 = 16.9 KB!)
static __device__ __forceinline__ int sm_idx(int i) { return i + (i >> 5); }

// Fast 4-pass Radix-8 4096-pt in-place shared-memory NTT (512 threads = 1 radix-8 butterfly/thread!).
// Uses the EXACT same bit-reversed DIT twiddle table `wtab` -> bit-for-bit identical to 12-pass radix-2,
// with 3x fewer __syncthreads() (4 vs 12) and 3x fewer shared-memory round-trips!
static __device__ __forceinline__ void ntt4096_smem(u32* __restrict__ sh, const u32* __restrict__ wtab, u32 p) {
    const int tid = threadIdx.x; // 0..511
    #pragma unroll
    for (int pass = 0; pass < 4; pass++) {
        const int s = pass * 3;
        const int h = 1 << s;            // 1, 8, 64, 512
        const int j = tid & (h - 1);
        const int blk = tid >> s;
        const int base = (blk << (s + 3)) + j;

        u32 a0 = sh[sm_idx(base + 0 * h)];
        u32 a1 = sh[sm_idx(base + 1 * h)];
        u32 a2 = sh[sm_idx(base + 2 * h)];
        u32 a3 = sh[sm_idx(base + 3 * h)];
        u32 a4 = sh[sm_idx(base + 4 * h)];
        u32 a5 = sh[sm_idx(base + 5 * h)];
        u32 a6 = sh[sm_idx(base + 6 * h)];
        u32 a7 = sh[sm_idx(base + 7 * h)];

        // Stage h
        {
            const u32 w1 = wtab[h + j];
            u32 v;
            v = mul_m(a1, w1, p); a1 = sub_m(a0, v, p); a0 = add_m(a0, v, p);
            v = mul_m(a3, w1, p); a3 = sub_m(a2, v, p); a2 = add_m(a2, v, p);
            v = mul_m(a5, w1, p); a5 = sub_m(a4, v, p); a4 = add_m(a4, v, p);
            v = mul_m(a7, w1, p); a7 = sub_m(a6, v, p); a6 = add_m(a6, v, p);
        }
        // Stage 2h
        {
            const u32 w20 = wtab[2 * h + j];
            const u32 w21 = wtab[2 * h + h + j];
            u32 v;
            v = mul_m(a2, w20, p); a2 = sub_m(a0, v, p); a0 = add_m(a0, v, p);
            v = mul_m(a3, w21, p); a3 = sub_m(a1, v, p); a1 = add_m(a1, v, p);
            v = mul_m(a6, w20, p); a6 = sub_m(a4, v, p); a4 = add_m(a4, v, p);
            v = mul_m(a7, w21, p); a7 = sub_m(a5, v, p); a5 = add_m(a5, v, p);
        }
        // Stage 4h
        {
            const u32 w40 = wtab[4 * h + 0 * h + j];
            const u32 w41 = wtab[4 * h + 1 * h + j];
            const u32 w42 = wtab[4 * h + 2 * h + j];
            const u32 w43 = wtab[4 * h + 3 * h + j];
            u32 v;
            v = mul_m(a4, w40, p); a4 = sub_m(a0, v, p); a0 = add_m(a0, v, p);
            v = mul_m(a5, w41, p); a5 = sub_m(a1, v, p); a1 = add_m(a1, v, p);
            v = mul_m(a6, w42, p); a6 = sub_m(a2, v, p); a2 = add_m(a2, v, p);
            v = mul_m(a7, w43, p); a7 = sub_m(a3, v, p); a3 = add_m(a3, v, p);
        }

        sh[sm_idx(base + 0 * h)] = a0;
        sh[sm_idx(base + 1 * h)] = a1;
        sh[sm_idx(base + 2 * h)] = a2;
        sh[sm_idx(base + 3 * h)] = a3;
        sh[sm_idx(base + 4 * h)] = a4;
        sh[sm_idx(base + 5 * h)] = a5;
        sh[sm_idx(base + 6 * h)] = a6;
        sh[sm_idx(base + 7 * h)] = a7;
        __syncthreads();
    }
}

__global__ void ntt_batch_kernel(u32* __restrict__ data, int count, int fwd, DevNtt t) {
    __shared__ u32 sh[D_SUB + D_SUB / 32];
    int b = blockIdx.x;
    if (b >= count) return;
    u32* poly = data + size_t(b) * D_SUB;
    u32 p = t.p;
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = poly[i];
        if (fwd) v = mul_m(v, t.psi_pows[i], p);
        sh[sm_idx(bitrev_d(i, 12))] = v;
    }
    __syncthreads();
    ntt4096_smem(sh, fwd ? t.w_fwd : t.w_inv, p);
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = sh[sm_idx(i)];
        if (!fwd) v = mul_m(mul_m(v, t.inv_n, p), t.inv_psi_pows[i], p);
        poly[i] = v;
    }
}

// Fast fused ModDown-in-NTT-domain by P=U (Radix-8 NTT + i32 rem_s -> 33KB smem, 3x fewer barriers!):
__global__ void moddown_ntt_kernel(
    const u32* __restrict__ rA, const u32* __restrict__ rB, const u32* __restrict__ rU,
    const u32* __restrict__ c0A, const u32* __restrict__ c0B,
    const int* __restrict__ c0_sk_opt,
    u32* __restrict__ outA, u32* __restrict__ outB,
    u32 invU_A, u32 invU_B, int count, int n_tok_per_b,
    DevNtt tA, DevNtt tB, DevNtt tU
) {
    __shared__ u32 sh[D_SUB + D_SUB / 32];
    __shared__ i32 rem_s[D_SUB];
    int idx = blockIdx.x;
    if (idx >= count) return;
    size_t off = size_t(idx) * D_SUB;

    // 1. INTT(rU) -> rem_s[0..D_SUB)
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = rU[off + i];
    __syncthreads();
    ntt4096_smem(sh, tU.w_inv, CF_U);
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 coeff = mul_m(mul_m(sh[sm_idx(i)], tU.inv_n, CF_U), tU.inv_psi_pows[i], CF_U);
        rem_s[i] = i32(cent_m(coeff, CF_U));
    }
    __syncthreads();

    // 2. NTT_A(rem_s) -> outA
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = smod_m(i64(rem_s[i]), CF_A);
        sh[sm_idx(bitrev_d(i, 12))] = mul_m(v, tA.psi_pows[i], CF_A);
    }
    __syncthreads();
    ntt4096_smem(sh, tA.w_fwd, CF_A);
    int b_idx = idx / n_tok_per_b;
    int tok_idx = idx % n_tok_per_b;
    const int* sk_tab = c0_sk_opt ? (c0_sk_opt + b_idx * D_SUB) : nullptr;
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = mul_m(sub_m(rA[off + i], sh[sm_idx(i)], CF_A), invU_A, CF_A);
        if (c0A) {
            int si = sk_tab ? sk_tab[i] : i;
            size_t c0_off = sk_tab ? (size_t(tok_idx) * D_SUB + si) : (off + si);
            v = add_m(v, c0A[c0_off], CF_A);
        }
        outA[off + i] = v;
    }
    __syncthreads();

    // 3. NTT_B(rem_s) -> outB
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = smod_m(i64(rem_s[i]), CF_B0);
        sh[sm_idx(bitrev_d(i, 12))] = mul_m(v, tB.psi_pows[i], CF_B0);
    }
    __syncthreads();
    ntt4096_smem(sh, tB.w_fwd, CF_B0);
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        u32 v = mul_m(sub_m(rB[off + i], sh[sm_idx(i)], CF_B0), invU_B, CF_B0);
        if (c0B) {
            int si = sk_tab ? sk_tab[i] : i;
            size_t c0_off = sk_tab ? (size_t(tok_idx) * D_SUB + si) : (off + si);
            v = add_m(v, c0B[c0_off], CF_B0);
        }
        outB[off + i] = v;
    }
}

// Fast fused digit decomposition in NTT domain (Radix-8 NTT + i32 sc -> 33KB smem, 3x fewer barriers!):
__global__ void decomp_ntt_kernel(
    const u32* __restrict__ c1A, const u32* __restrict__ c1B,
    u32* __restrict__ d0B, u32* __restrict__ d0U,
    u32* __restrict__ d1A, u32* __restrict__ d1U,
    int count, DevNtt tA, DevNtt tB, DevNtt tU
) {
    __shared__ u32 sh[D_SUB + D_SUB / 32];
    __shared__ i32 sc[D_SUB];
    int idx = blockIdx.x;
    if (idx >= count) return;
    size_t off = size_t(idx) * D_SUB;

    // --- Part 0: INTT_A(c1A) -> sc -> NTT_B(d0B), NTT_U(d0U) ---
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = c1A[off + i];
    __syncthreads();
    ntt4096_smem(sh, tA.w_inv, CF_A);
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        sc[i] = i32(cent_m(mul_m(mul_m(sh[sm_idx(i)], tA.inv_n, CF_A), tA.inv_psi_pows[i], CF_A), CF_A));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = mul_m(smod_m(i64(sc[i]), CF_B0), tB.psi_pows[i], CF_B0);
    __syncthreads();
    ntt4096_smem(sh, tB.w_fwd, CF_B0);
    for (int i = threadIdx.x; i < D_SUB; i += 512) d0B[off + i] = sh[sm_idx(i)];
    __syncthreads();
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = mul_m(smod_m(i64(sc[i]), CF_U), tU.psi_pows[i], CF_U);
    __syncthreads();
    ntt4096_smem(sh, tU.w_fwd, CF_U);
    for (int i = threadIdx.x; i < D_SUB; i += 512) d0U[off + i] = sh[sm_idx(i)];
    __syncthreads();

    // --- Part 1: INTT_B(c1B) -> sc -> NTT_A(d1A), NTT_U(d1U) ---
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = c1B[off + i];
    __syncthreads();
    ntt4096_smem(sh, tB.w_inv, CF_B0);
    for (int i = threadIdx.x; i < D_SUB; i += 512) {
        sc[i] = i32(cent_m(mul_m(mul_m(sh[sm_idx(i)], tB.inv_n, CF_B0), tB.inv_psi_pows[i], CF_B0), CF_B0));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = mul_m(smod_m(i64(sc[i]), CF_A), tA.psi_pows[i], CF_A);
    __syncthreads();
    ntt4096_smem(sh, tA.w_fwd, CF_A);
    for (int i = threadIdx.x; i < D_SUB; i += 512) d1A[off + i] = sh[sm_idx(i)];
    __syncthreads();
    for (int i = threadIdx.x; i < D_SUB; i += 512) sh[sm_idx(bitrev_d(i, 12))] = mul_m(smod_m(i64(sc[i]), CF_U), tU.psi_pows[i], CF_U);
    __syncthreads();
    ntt4096_smem(sh, tU.w_fwd, CF_U);
    for (int i = threadIdx.x; i < D_SUB; i += 512) d1U[off + i] = sh[sm_idx(i)];
}

// Fast coeff-domain digit decomposition (from coeff c1A, c1B -> NTT d0A,d0B,d0U,d1A,d1B,d1U)
__global__ void coeff_to_digits_kernel(
    const u32* __restrict__ c1A, const u32* __restrict__ c1B,
    u32* __restrict__ d0A, u32* __restrict__ d0B, u32* __restrict__ d0U,
    u32* __restrict__ d1A, u32* __restrict__ d1B, u32* __restrict__ d1U,
    int count
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * D_SUB;
    if (idx >= tot) return;
    i64 vA = cent_m(c1A[idx], CF_A), vB = cent_m(c1B[idx], CF_B0);
    d0A[idx] = smod_m(vA, CF_A); d0B[idx] = smod_m(vA, CF_B0); d0U[idx] = smod_m(vA, CF_U);
    d1A[idx] = smod_m(vB, CF_A); d1B[idx] = smod_m(vB, CF_B0); d1U[idx] = smod_m(vB, CF_U);
}

// Single-launch ALL-64 BABY key-switch dot (key read ONCE into registers across ALL n_tok tokens!)
// Grid: (D_SUB/256, B_ROT) -> computes rbA,rbB,rbU,raA,raB,raU for b=1..63 (b=0 copied separately!)
__global__ void baby_d2_all_kernel(
    const u32* __restrict__ d0A, const u32* __restrict__ d0B, const u32* __restrict__ d0U,
    const u32* __restrict__ d1A, const u32* __restrict__ d1B, const u32* __restrict__ d1U,
    const u32* __restrict__ ksk_baby, // [64][2 dig][2 pol(b,a)][3 limbs][D]
    const int* __restrict__ baby_sk,  // [64][D] eval index perm
    u32* __restrict__ rbA, u32* __restrict__ rbB, u32* __restrict__ rbU,
    u32* __restrict__ raA, u32* __restrict__ raB, u32* __restrict__ raU,
    int n_tok
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (k >= D_SUB || b == 0) return;
    int sk = baby_sk[b * D_SUB + k];
    const u32* kb = ksk_baby + size_t(b) * 2 * 2 * 3 * D_SUB + k;
    constexpr size_t KD = 2 * 3 * D_SUB, KP = 3 * D_SUB;
    // Load 12 key words ONCE into registers!
    u32 kb0A = kb[0*KD + 0*KP + 0*D_SUB], kb1A = kb[1*KD + 0*KP + 0*D_SUB];
    u32 kb0B = kb[0*KD + 0*KP + 1*D_SUB], kb1B = kb[1*KD + 0*KP + 1*D_SUB];
    u32 kb0U = kb[0*KD + 0*KP + 2*D_SUB], kb1U = kb[1*KD + 0*KP + 2*D_SUB];
    u32 ka0A = kb[0*KD + 1*KP + 0*D_SUB], ka1A = kb[1*KD + 1*KP + 0*D_SUB];
    u32 ka0B = kb[0*KD + 1*KP + 1*D_SUB], ka1B = kb[1*KD + 1*KP + 1*D_SUB];
    u32 ka0U = kb[0*KD + 1*KP + 2*D_SUB], ka1U = kb[1*KD + 1*KP + 2*D_SUB];

    size_t out_b = size_t(b) * n_tok * D_SUB;
    for (int t = 0; t < n_tok; t++) {
        size_t s = size_t(t) * D_SUB + sk;
        size_t d = out_b + size_t(t) * D_SUB + k;
        u32 x0A = d0A[s], x0B = d0B[s], x0U = d0U[s];
        u32 x1A = d1A[s], x1B = d1B[s], x1U = d1U[s];
        rbA[d] = add_m(mul_m(x0A, kb0A, CF_A),  mul_m(x1A, kb1A, CF_A),  CF_A);
        rbB[d] = add_m(mul_m(x0B, kb0B, CF_B0), mul_m(x1B, kb1B, CF_B0), CF_B0);
        rbU[d] = add_m(mul_m(x0U, kb0U, CF_U),  mul_m(x1U, kb1U, CF_U),  CF_U);
        raA[d] = add_m(mul_m(x0A, ka0A, CF_A),  mul_m(x1A, ka1A, CF_A),  CF_A);
        raB[d] = add_m(mul_m(x0B, ka0B, CF_B0), mul_m(x1B, ka1B, CF_B0), CF_B0);
        raU[d] = add_m(mul_m(x0U, ka0U, CF_U),  mul_m(x1U, ka1U, CF_U),  CF_U);
    }
}

// Single-launch ALL-64 GIANT sum kernel (accumulates g=0..63 in registers per (tok, k)!)
// For g=0 (identity): adds g0[0,tok,k] to sum_c0 and g1[0,tok,k] directly to final output (via scale U? Better: add g1[0] after div_p!).
// Wait: we multiply g1[0] by U mod A,B0 (0 mod U) -> folds g=0 cleanly into the EXACT SAME single div_p!!
__global__ void giant_d2_sum_kernel(
    const u32* __restrict__ g0A, const u32* __restrict__ g0B,
    const u32* __restrict__ g1A, const u32* __restrict__ g1B, // d0A == g1A, d1B == g1B!
    const u32* __restrict__ d0B, const u32* __restrict__ d0U,
    const u32* __restrict__ d1A, const u32* __restrict__ d1U,
    const u32* __restrict__ ksk_giant, // [64][2][2][3][D]
    const int* __restrict__ giant_sk,  // [64][D]
    u32* __restrict__ sum_c0A, u32* __restrict__ sum_c0B,
    u32* __restrict__ sum_rbA, u32* __restrict__ sum_rbB, u32* __restrict__ sum_rbU,
    u32* __restrict__ sum_raA, u32* __restrict__ sum_raB, u32* __restrict__ sum_raU,
    int n_tok
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (k >= D_SUB || t >= n_tok) return;
    constexpr size_t KD = 2 * 3 * D_SUB, KP = 3 * D_SUB;
    size_t tok_off = size_t(t) * D_SUB;

    // Start with g=0 (identity): c0 += g0[0], ra += g1[0] * U (mod A, B0; 0 mod U!)
    u32 c0a = g0A[tok_off + k], c0b = g0B[tok_off + k];
    u32 rba = 0, rbb = 0, rbu = 0;
    u32 raa = mul_m(g1A[tok_off + k], CF_U % CF_A, CF_A);
    u32 rab = mul_m(g1B[tok_off + k], CF_U % CF_B0, CF_B0);
    u32 rau = 0;

    for (int g = 1; g < G_ROT; g++) {
        int sk = giant_sk[g * D_SUB + k];
        size_t s = (size_t(g) * n_tok + t) * D_SUB + sk;
        c0a = add_m(c0a, g0A[s], CF_A);
        c0b = add_m(c0b, g0B[s], CF_B0);
        u32 x0A = g1A[s], x0B = d0B[s], x0U = d0U[s];
        u32 x1A = d1A[s], x1B = g1B[s], x1U = d1U[s];
        const u32* kg = ksk_giant + size_t(g) * 2 * 2 * 3 * D_SUB + k;
        rba = add_m(rba, add_m(mul_m(x0A, kg[0*KD + 0*KP + 0*D_SUB], CF_A),  mul_m(x1A, kg[1*KD + 0*KP + 0*D_SUB], CF_A),  CF_A),  CF_A);
        rbb = add_m(rbb, add_m(mul_m(x0B, kg[0*KD + 0*KP + 1*D_SUB], CF_B0), mul_m(x1B, kg[1*KD + 0*KP + 1*D_SUB], CF_B0), CF_B0), CF_B0);
        rbu = add_m(rbu, add_m(mul_m(x0U, kg[0*KD + 0*KP + 2*D_SUB], CF_U),  mul_m(x1U, kg[1*KD + 0*KP + 2*D_SUB], CF_U),  CF_U),  CF_U);
        raa = add_m(raa, add_m(mul_m(x0A, kg[0*KD + 1*KP + 0*D_SUB], CF_A),  mul_m(x1A, kg[1*KD + 1*KP + 0*D_SUB], CF_A),  CF_A),  CF_A);
        rab = add_m(rab, add_m(mul_m(x0B, kg[0*KD + 1*KP + 1*D_SUB], CF_B0), mul_m(x1B, kg[1*KD + 1*KP + 1*D_SUB], CF_B0), CF_B0), CF_B0);
        rau = add_m(rau, add_m(mul_m(x0U, kg[0*KD + 1*KP + 2*D_SUB], CF_U),  mul_m(x1U, kg[1*KD + 1*KP + 2*D_SUB], CF_U),  CF_U),  CF_U);
    }
    sum_c0A[tok_off + k] = c0a; sum_c0B[tok_off + k] = c0b;
    sum_rbA[tok_off + k] = rba; sum_rbB[tok_off + k] = rbb; sum_rbU[tok_off + k] = rbu;
    sum_raA[tok_off + k] = raa; sum_raB[tok_off + k] = rab; sum_raU[tok_off + k] = rau;
}

// Signed 7-bit 4-limb decomposition for exact INT8 TC cublasGemmStridedBatchedEx mod p
__device__ __forceinline__ void decomp7_d(u32 x, u32 p, i8 d[4]) {
    i32 v = i32(cent_m(x, p));
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        i32 r = v & 127;
        if (r >= 64) r -= 128;
        d[i] = i8(r);
        v = (v - r) >> 7;
    }
}
__global__ void split_w_cat_b(const u32* __restrict__ W, i8* __restrict__ Wd, int batch, int M, int K, u32 p) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(batch) * M * K;
    if (idx >= tot) return;
    int k = idx % K; size_t bm = idx / K;
    i8 d[4]; decomp7_d(W[idx], p, d);
    i8* dst = Wd + bm * (4 * K) + k;
    dst[0 * K] = d[0]; dst[1 * K] = d[1]; dst[2 * K] = d[2]; dst[3 * K] = d[3];
}
__global__ void split_x_rev_b(const u32* __restrict__ X, i8* __restrict__ Xd, int batch, int N, int K, u32 p) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(batch) * N * K;
    if (idx >= tot) return;
    int k = idx % K; size_t bn = idx / K;
    i8 d[4]; decomp7_d(X[idx], p, d);
    i8* dst = Xd + bn * (4 * K) + k;
    dst[0 * K] = d[3]; dst[1 * K] = d[2]; dst[2 * K] = d[1]; dst[3 * K] = d[0];
}
static __host__ __device__ __forceinline__ u32 rem_barrett_u64(u64 t, u32 p, u64 mu) {
#ifdef __CUDA_ARCH__
    u64 q = __umul64hi(t, mu);
#else
    u64 q = u64((u128(t) * u128(mu)) >> 64);
#endif
    u64 r = t - q * u64(p);
    if (r >= u64(p)) r -= u64(p);
    if (r >= u64(p)) r -= u64(p);
    return u32(r);
}
__global__ void recomb_tile_b(const i32* __restrict__ C, u32* __restrict__ out, size_t tile_elems, u32 p) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tile_elems) return;
    u64 mu = (p == CF_A) ? MU_A : ((p == CF_B0) ? MU_B0 : MU_U);
    i64 acc = 0;
    #pragma unroll
    for (int k = 6; k >= 0; k--) {
        i64 v = acc * 128LL + i64(C[size_t(k) * tile_elems + idx]);
        if (v >= 0) {
            acc = i64(rem_barrett_u64(u64(v), p, mu));
        } else {
            u32 r = rem_barrett_u64(u64(-v), p, mu);
            acc = r ? i64(p - r) : 0LL;
        }
    }
    out[idx] = u32(acc);
}

__global__ void pack_baby_for_tc_kernel(const u32* __restrict__ b0, const u32* __restrict__ b1, u32* __restrict__ X_tc, int n_tok, int B) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(D_SUB) * (2 * n_tok) * B;
    if (idx >= tot) return;
    int bb = idx % B;
    int n = (idx / B) % (2 * n_tok);
    int k = idx / ((2 * n_tok) * B);
    int tok = (n < n_tok) ? n : (n - n_tok);
    const u32* src = (n < n_tok) ? b0 : b1;
    X_tc[idx] = src[(size_t(bb) * n_tok + tok) * D_SUB + k];
}

__global__ void unpack_tc_to_giant_kernel(const u32* __restrict__ Y_tc, u32* __restrict__ g0, u32* __restrict__ g1, int n_tok, int G, int accum, u32 p) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(G) * (2 * n_tok) * D_SUB;
    if (idx >= tot) return;
    int k = idx % D_SUB;
    int n = (idx / D_SUB) % (2 * n_tok);
    int gg = idx / ((2 * n_tok) * D_SUB);
    u32 v = Y_tc[(size_t(k) * (2 * n_tok) + n) * G + gg];
    size_t dst = (size_t(gg) * n_tok + (n < n_tok ? n : (n - n_tok))) * D_SUB + k;
    u32* out = (n < n_tok) ? g0 : g1;
    out[dst] = accum ? add_m(out[dst], v, p) : v;
}

// GPU unpack of Orbits(4096,1,1) small-int V0 [2048, 2, 4096] -> [G*B, D_SUB] mod A and B0 (applying tau_{Ge^-1})
__global__ void orbits_unpack_perm_kernel(
    const i16* __restrict__ lo, const i8* __restrict__ hi, int is_i16,
    const int* __restrict__ ge_inv_perm, // [64][D_SUB] packed (neg<<16)|src_j (wait: dst_j <- src_j)
    u32* __restrict__ polyA, u32* __restrict__ polyB
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(G_ROT) * B_ROT * D_SUB;
    if (idx >= tot) return;
    int dj = idx % D_SUB;
    int gb = idx / D_SUB;
    int g = gb / B_ROT, b = gb % B_ROT;
    int sg = g / 32, gg = g % 32;
    int s = B_ROT * gg + b;
    int spec = ge_inv_perm[g * D_SUB + dj];
    int sj = spec & 0xFFFF;
    bool neg = (spec >> 16) != 0;
    size_t src_i = (size_t(s) * 2 + sg) * D_SUB + sj;
    i32 val = is_i16 ? i32(lo[src_i]) : (i32(uint16_t(lo[src_i])) + i32(hi[src_i]) * 65536);
    if (neg) val = -val;
    polyA[idx] = smod_m(i64(val), CF_A);
    polyB[idx] = smod_m(i64(val), CF_B0);
}

// Fused 32x32 shared-memory transpose [G*B=4096, D_SUB=4096] -> [D_SUB, G, 4_limbs, B] signed 7-bit split!
// Eliminates writing & re-reading 128 MB d_WA/d_WB per Orbits block (115 GB HBM traffic saved across 32L!).
__global__ void transpose_split_w_kernel(const u32* __restrict__ in, i8* __restrict__ Wd, u32 p) {
    __shared__ u32 tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < D_SUB && y < D_SUB) tile[threadIdx.y][threadIdx.x] = in[size_t(y) * D_SUB + x];
    __syncthreads();
    int gb = blockIdx.y * 32 + threadIdx.x; // 0..4095 = g*64 + b
    int k  = blockIdx.x * 32 + threadIdx.y; // 0..4095 = eval index
    if (gb < D_SUB && k < D_SUB) {
        u32 val = tile[threadIdx.x][threadIdx.y];
        i8 d[4]; decomp7_d(val, p, d);
        int g = gb >> 6;
        int b = gb & 63;
        i8* dst = Wd + (size_t(k) * G_ROT + g) * (4 * B_ROT) + b;
        dst[0 * B_ROT] = d[0];
        dst[1 * B_ROT] = d[1];
        dst[2 * B_ROT] = d[2];
        dst[3 * B_ROT] = d[3];
    }
}

// Direct-from-CtBuf narrow_ms + split_cosets fused!
// Reads live n32sph CtBuf (base + ct*ct_stride + part*part_stride + row*N_BIG, rows 0,1 = q0,q1) directly on GPU!
__global__ void ctbuf_narrow_split_kernel(
    const u32* __restrict__ ct_base, u64 ct_stride, u64 part_stride,
    u32* __restrict__ oc0A, u32* __restrict__ oc0B,
    u32* __restrict__ d0A, u32* __restrict__ d0B, u32* __restrict__ d0U,
    u32* __restrict__ d1A, u32* __restrict__ d1B, u32* __restrict__ d1U,
    u32 q0, u32 q1, u32 inv_q0_q1, int n_cts
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_cts) * T_COS * D_SUB;
    if (idx >= tot) return;
    int j = idx % D_SUB;
    int r = (idx / D_SUB) % T_COS;
    int ct = idx / (T_COS * D_SUB);
    int pos = r + j * T_COS;
    const u32* p0 = ct_base + ct * ct_stride;
    const u32* p1 = p0 + part_stride;
    u64 q01 = u64(q0) * u64(q1), q01_h = q01 / 2;
    auto ms_one = [&](u32 r0, u32 r1, u32& outA, u32& outB) {
        u64 diff = (u64(r1) + u64(q1) - (u64(r0) % q1)) % q1;
        u64 k = (u128(diff) * u128(inv_q0_q1)) % q1;
        u64 v = u64(r0) + k * u64(q0);
        i64 sv = (v > q01_h) ? (i64(v) - i64(q01)) : i64(v);
        i128 num = i128(sv) * i128(CF_Q);
        i64 qv = (num >= 0) ? i64((num + i128(q01_h)) / i128(q01)) : -i64((-num + i128(q01_h)) / i128(q01));
        outA = smod_m(qv, CF_A); outB = smod_m(qv, CF_B0);
    };
    u32 c0a, c0b, c1a, c1b;
    ms_one(p0[pos], p0[N_BIG + pos], c0a, c0b);
    ms_one(p1[pos], p1[N_BIG + pos], c1a, c1b);
    oc0A[idx] = c0a; oc0B[idx] = c0b;
    i64 vA = cent_m(c1a, CF_A), vB = cent_m(c1b, CF_B0);
    d0A[idx] = smod_m(vA, CF_A); d0B[idx] = smod_m(vA, CF_B0); d0U[idx] = smod_m(vA, CF_U);
    d1A[idx] = smod_m(vB, CF_A); d1B[idx] = smod_m(vB, CF_B0); d1U[idx] = smod_m(vB, CF_U);
}

__global__ void ks_in_dot_kernel(
    const u32* __restrict__ d0A, const u32* __restrict__ d0B, const u32* __restrict__ d0U,
    const u32* __restrict__ d1A, const u32* __restrict__ d1B, const u32* __restrict__ d1U,
    const u32* __restrict__ ksk_in,
    const u32* __restrict__ oddA, const u32* __restrict__ oddB, const u32* __restrict__ oddU,
    u32* __restrict__ rbA, u32* __restrict__ rbB, u32* __restrict__ rbU,
    u32* __restrict__ raA, u32* __restrict__ raB, u32* __restrict__ raU,
    int n_cts
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_cts) * T_COS * D_SUB;
    if (idx >= tot) return;
    int k = idx % D_SUB;
    int t = (idx / D_SUB) % T_COS;
    int ct = idx / (T_COS * D_SUB);
    u32 bA = 0, bB = 0, bU = 0, aA = 0, aB = 0, aU = 0;
    size_t base_ct = size_t(ct) * T_COS * D_SUB;
    constexpr size_t ks_cos = 2 * 2 * 3 * D_SUB, ks_dig = 2 * 3 * D_SUB, ks_pol = 3 * D_SUB;
    for (int r = 0; r < T_COS; r++) {
        int u = (t - r + T_COS) % T_COS;
        bool mulY = (r > t);
        size_t sidx = base_ct + size_t(r) * D_SUB + k;
        u32 x0A = d0A[sidx], x0B = d0B[sidx], x0U = d0U[sidx];
        u32 x1A = d1A[sidx], x1B = d1B[sidx], x1U = d1U[sidx];
        if (mulY) {
            x0A = mul_m(x0A, oddA[k], CF_A); x0B = mul_m(x0B, oddB[k], CF_B0); x0U = mul_m(x0U, oddU[k], CF_U);
            x1A = mul_m(x1A, oddA[k], CF_A); x1B = mul_m(x1B, oddB[k], CF_B0); x1U = mul_m(x1U, oddU[k], CF_U);
        }
        const u32* kp = ksk_in + size_t(u) * ks_cos + k;
        bA = add_m(bA, add_m(mul_m(x0A, kp[0*ks_dig + 0*ks_pol + 0*D_SUB], CF_A),  mul_m(x1A, kp[1*ks_dig + 0*ks_pol + 0*D_SUB], CF_A),  CF_A),  CF_A);
        bB = add_m(bB, add_m(mul_m(x0B, kp[0*ks_dig + 0*ks_pol + 1*D_SUB], CF_B0), mul_m(x1B, kp[1*ks_dig + 0*ks_pol + 1*D_SUB], CF_B0), CF_B0), CF_B0);
        bU = add_m(bU, add_m(mul_m(x0U, kp[0*ks_dig + 0*ks_pol + 2*D_SUB], CF_U),  mul_m(x1U, kp[1*ks_dig + 0*ks_pol + 2*D_SUB], CF_U),  CF_U),  CF_U);
        aA = add_m(aA, add_m(mul_m(x0A, kp[0*ks_dig + 1*ks_pol + 0*D_SUB], CF_A),  mul_m(x1A, kp[1*ks_dig + 1*ks_pol + 0*D_SUB], CF_A),  CF_A),  CF_A);
        aB = add_m(aB, add_m(mul_m(x0B, kp[0*ks_dig + 1*ks_pol + 1*D_SUB], CF_B0), mul_m(x1B, kp[1*ks_dig + 1*ks_pol + 1*D_SUB], CF_B0), CF_B0), CF_B0);
        aU = add_m(aU, add_m(mul_m(x0U, kp[0*ks_dig + 1*ks_pol + 2*D_SUB], CF_U),  mul_m(x1U, kp[1*ks_dig + 1*ks_pol + 2*D_SUB], CF_U),  CF_U),  CF_U);
    }
    rbA[idx] = bA; rbB[idx] = bB; rbU[idx] = bU;
    raA[idx] = aA; raB[idx] = aB; raU[idx] = aU;
}

__global__ void div_p_kernel(
    const u32* __restrict__ rbA, const u32* __restrict__ rbB, const u32* __restrict__ rbU,
    const u32* __restrict__ raA, const u32* __restrict__ raB, const u32* __restrict__ raU,
    const u32* __restrict__ c0A, const u32* __restrict__ c0B,
    u32* __restrict__ o0A, u32* __restrict__ o0B,
    u32* __restrict__ o1A, u32* __restrict__ o1B,
    u32 invU_A, u32 invU_B, int count, int n_len
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * n_len;
    if (idx >= tot) return;
    i64 sb = cent_m(rbU[idx], CF_U), sa = cent_m(raU[idx], CF_U);
    u32 bA = mul_m(sub_m(rbA[idx], smod_m(sb, CF_A),  CF_A),  invU_A, CF_A);
    u32 bB = mul_m(sub_m(rbB[idx], smod_m(sb, CF_B0), CF_B0), invU_B, CF_B0);
    u32 aA = mul_m(sub_m(raA[idx], smod_m(sa, CF_A),  CF_A),  invU_A, CF_A);
    u32 aB = mul_m(sub_m(raB[idx], smod_m(sa, CF_B0), CF_B0), invU_B, CF_B0);
    if (c0A) { bA = add_m(bA, c0A[idx], CF_A); bB = add_m(bB, c0B[idx], CF_B0); }
    o0A[idx] = bA; o0B[idx] = bB; o1A[idx] = aA; o1B[idx] = aB;
}

__global__ void merge_cosets_kernel(
    const u32* __restrict__ cf0A, const u32* __restrict__ cf0B,
    const u32* __restrict__ cf1A, const u32* __restrict__ cf1B,
    u32* __restrict__ o0A, u32* __restrict__ o0B,
    u32* __restrict__ d0A, u32* __restrict__ d0B, u32* __restrict__ d0U,
    u32* __restrict__ d1A, u32* __restrict__ d1B, u32* __restrict__ d1U,
    int n_cts
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_cts) * T_COS * D_SUB;
    if (idx >= tot) return;
    int j = idx % D_SUB, r = (idx / D_SUB) % T_COS, ct = idx / (T_COS * D_SUB);
    size_t dst = size_t(ct) * N_BIG + r + j * T_COS;
    o0A[dst] = cf0A[idx]; o0B[dst] = cf0B[idx];
    i64 vA = cent_m(cf1A[idx], CF_A), vB = cent_m(cf1B[idx], CF_B0);
    d0A[dst] = smod_m(vA, CF_A); d0B[dst] = smod_m(vA, CF_B0); d0U[dst] = smod_m(vA, CF_U);
    d1A[dst] = smod_m(vB, CF_A); d1B[dst] = smod_m(vB, CF_B0); d1U[dst] = smod_m(vB, CF_U);
}

__global__ void ks_1key_dot_kernel(
    const u32* __restrict__ d0A, const u32* __restrict__ d0B, const u32* __restrict__ d0U,
    const u32* __restrict__ d1A, const u32* __restrict__ d1B, const u32* __restrict__ d1U,
    const u32* __restrict__ ksk,
    u32* __restrict__ rbA, u32* __restrict__ rbB, u32* __restrict__ rbU,
    u32* __restrict__ raA, u32* __restrict__ raB, u32* __restrict__ raU,
    int count, int n_len
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(count) * n_len;
    if (idx >= tot) return;
    int k = idx % n_len;
    size_t ks_dig = size_t(2) * 3 * n_len, ks_pol = size_t(3) * n_len;
    u32 x0A = d0A[idx], x0B = d0B[idx], x0U = d0U[idx];
    u32 x1A = d1A[idx], x1B = d1B[idx], x1U = d1U[idx];
    rbA[idx] = add_m(mul_m(x0A, ksk[0*ks_dig + 0*ks_pol + 0*n_len + k], CF_A),  mul_m(x1A, ksk[1*ks_dig + 0*ks_pol + 0*n_len + k], CF_A),  CF_A);
    rbB[idx] = add_m(mul_m(x0B, ksk[0*ks_dig + 0*ks_pol + 1*n_len + k], CF_B0), mul_m(x1B, ksk[1*ks_dig + 0*ks_pol + 1*n_len + k], CF_B0), CF_B0);
    rbU[idx] = add_m(mul_m(x0U, ksk[0*ks_dig + 0*ks_pol + 2*n_len + k], CF_U),  mul_m(x1U, ksk[1*ks_dig + 0*ks_pol + 2*n_len + k], CF_U),  CF_U);
    raA[idx] = add_m(mul_m(x0A, ksk[0*ks_dig + 1*ks_pol + 0*n_len + k], CF_A),  mul_m(x1A, ksk[1*ks_dig + 1*ks_pol + 0*n_len + k], CF_A),  CF_A);
    raB[idx] = add_m(mul_m(x0B, ksk[0*ks_dig + 1*ks_pol + 1*n_len + k], CF_B0), mul_m(x1B, ksk[1*ks_dig + 1*ks_pol + 1*n_len + k], CF_B0), CF_B0);
    raU[idx] = add_m(mul_m(x0U, ksk[0*ks_dig + 1*ks_pol + 2*n_len + k], CF_U),  mul_m(x1U, ksk[1*ks_dig + 1*ks_pol + 2*n_len + k], CF_U),  CF_U);
}

// Direct-to-CtBuf land_ms (supports out_limbs = 2 -> q[0..1] OR out_limbs = 3 -> q[0..2]!)
__global__ void ctbuf_land_ms_kernel(
    const u32* __restrict__ c0A, const u32* __restrict__ c0B,
    const u32* __restrict__ c1A, const u32* __restrict__ c1B,
    u32* __restrict__ ct_base, u64 ct_stride, u64 part_stride,
    u32 inv_A_B, u32 q0, u32 q1, u32 q2, int out_limbs, int n_cts
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_cts) * N_BIG;
    if (idx >= tot) return;
    int ct = idx / N_BIG, pos = idx % N_BIG;
    u128 q_tgt = (out_limbs == 2) ? (u128(q0) * u128(q1)) : (u128(q0) * u128(q1) * u128(q2));
    u64 q_quo = u64(q_tgt / u128(CF_Q));
    u64 q_rem = u64(q_tgt % u128(CF_Q));
    u64 ab_h = CF_Q / 2;
    auto ms_up = [&](u32 rA, u32 rB, u32* dst_part) {
        u64 diff = (u64(rB) + u64(CF_B0) - (u64(rA) % CF_B0)) % CF_B0;
        u64 k = (u128(diff) * u128(inv_A_B)) % CF_B0;
        u64 v = u64(rA) + k * u64(CF_A);
        i64 sv = (v > ab_h) ? (i64(v) - i64(CF_Q)) : i64(v);
        i128 asv = sv >= 0 ? i128(sv) : -i128(sv);
        i128 qv = asv * i128(q_quo) + ((asv * i128(q_rem) + i128(ab_h)) / i128(CF_Q));
        if (sv < 0) qv = -qv;
        i128 r0 = qv % i128(q0); if (r0 < 0) r0 += q0;
        i128 r1 = qv % i128(q1); if (r1 < 0) r1 += q1;
        dst_part[pos] = u32(r0);
        dst_part[N_BIG + pos] = u32(r1);
        if (out_limbs == 3) {
            i128 r2 = qv % i128(q2); if (r2 < 0) r2 += q2;
            dst_part[2 * N_BIG + pos] = u32(r2);
        }
    };
    u32* p0 = ct_base + ct * ct_stride;
    u32* p1 = p0 + part_stride;
    ms_up(c0A[idx], c0B[idx], p0);
    ms_up(c1A[idx], c1B[idx], p1);
}

// Fast 2-pass shared-memory coalesced 65,536-pt NTT (ONLY 2 launches instead of 19 -> ~6x faster!)
__global__ void ntt65k_pass1_kernel(
    const u32* __restrict__ in, u32* __restrict__ tmp,
    const u32* __restrict__ psi, const u32* __restrict__ wtab,
    u32 p, int fwd
) {
    __shared__ u32 smem[256];
    int tile = blockIdx.x, ct = blockIdx.y, tid = threadIdx.x;
    int b0 = tile * 256 + tid, b1 = b0 + 128;
    int s0 = bitrev_d(b0, 16), s1 = bitrev_d(b1, 16);
    const u32* pin = in + size_t(ct) * N_BIG;
    u32 v0 = pin[s0], v1 = pin[s1];
    if (fwd) { v0 = mul_m(v0, psi[s0], p); v1 = mul_m(v1, psi[s1], p); }
    smem[tid] = v0; smem[tid + 128] = v1;
    __syncthreads();
    #pragma unroll
    for (int half = 1; half < 256; half <<= 1) {
        int j = tid & (half - 1);
        int i = (tid - j) * 2 + j;
        u32 u = smem[i], v = mul_m(smem[i + half], wtab[half + j], p);
        smem[i] = add_m(u, v, p);
        smem[i + half] = sub_m(u, v, p);
        __syncthreads();
    }
    u32* pout = tmp + size_t(ct) * N_BIG + tile * 256;
    pout[tid] = smem[tid];
    pout[tid + 128] = smem[tid + 128];
}

__global__ void ntt65k_pass2_kernel(
    const u32* __restrict__ tmp, u32* __restrict__ out,
    const u32* __restrict__ wtab, const u32* __restrict__ inv_psi,
    u32 inv_n, u32 p, int fwd
) {
    __shared__ u32 smem[256][9];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 8 + tx, ct = blockIdx.y;
    const u32* ptmp = tmp + size_t(ct) * N_BIG;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int r = u * 32 + ty;
        smem[r][tx] = ptmp[r * 256 + col];
    }
    __syncthreads();
    #pragma unroll
    for (int h = 1; h < 256; h <<= 1) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int kk = u * 32 + ty;
            int jr = kk & (h - 1);
            int r0 = (kk - jr) * 2 + jr;
            int r1 = r0 + h;
            u32 a = smem[r0][tx];
            u32 b = mul_m(smem[r1][tx], wtab[256 * h + 256 * jr + col], p);
            smem[r0][tx] = add_m(a, b, p);
            smem[r1][tx] = sub_m(a, b, p);
        }
        __syncthreads();
    }
    u32* pout = out + size_t(ct) * N_BIG;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int r = u * 32 + ty;
        int idx = r * 256 + col;
        u32 v = smem[r][tx];
        if (!fwd) v = mul_m(mul_m(v, inv_n, p), inv_psi[idx], p);
        pout[idx] = v;
    }
}

static void launch_ntt65k(u32* d_in, u32* d_tmp, int n_cts, int fwd, const Ntt65k& t, cudaStream_t st) {
    const u32* wtab = fwd ? t.w_fwd : t.w_inv;
    ntt65k_pass1_kernel<<<dim3(256, n_cts), 128, 0, st>>>(d_in, d_tmp, t.psi_pows, wtab, t.p, fwd);
    ntt65k_pass2_kernel<<<dim3(32, n_cts), dim3(8, 32), 0, st>>>(d_tmp, d_in, wtab, t.inv_psi_pows, t.inv_n, t.p, fwd);
}

static void gen_dnum2_ksk(
    const std::vector<i64>& s_src_coeff,
    const std::vector<std::vector<u32>>& s_dst_eval,
    const std::vector<NttTable>& ntts,
    std::mt19937_64& rng, u32* out_ksk
) {
    int N = int(s_src_coeff.size());
    const u32 ps[3] = {CF_A, CF_B0, CF_U};
    std::normal_distribution<double> dg(0.0, 3.2);
    std::vector<u32> s_src_eval[3];
    for (int l = 0; l < 3; l++) {
        s_src_eval[l].resize(N);
        for (int i = 0; i < N; i++) s_src_eval[l][i] = smod_m(s_src_coeff[i], ps[l]);
        ntts[l].fwd(s_src_eval[l].data());
    }
    for (int d = 0; d < 2; d++) {
        std::vector<u32> a_ev[3], e_ev[3];
        std::vector<i64> e_c(N);
        for (int i = 0; i < N; i++) e_c[i] = std::max(-32LL, std::min(32LL, llround(dg(rng))));
        for (int l = 0; l < 3; l++) {
            std::uniform_int_distribution<u32> ud(0, ps[l] - 1);
            a_ev[l].resize(N); e_ev[l].resize(N);
            for (int i = 0; i < N; i++) { a_ev[l][i] = ud(rng); e_ev[l][i] = smod_m(e_c[i], ps[l]); }
            ntts[l].fwd(a_ev[l].data()); ntts[l].fwd(e_ev[l].data());
        }
        size_t off_d = size_t(d) * 2 * 3 * N;
        for (int l = 0; l < 3; l++) {
            u32 p = ps[l], msg_scale = (l == d) ? (CF_U % p) : 0u;
            for (int i = 0; i < N; i++) {
                u32 m = mul_m(msg_scale, s_src_eval[l][i], p);
                u32 sa = mul_m(a_ev[l][i], s_dst_eval[l][i], p);
                out_ksk[off_d + size_t(0) * 3 * N + size_t(l) * N + i] = add_m(sub_m(m, sa, p), e_ev[l][i], p);
                out_ksk[off_d + size_t(1) * 3 * N + size_t(l) * N + i] = a_ev[l][i];
            }
        }
    }
}

static int exp_mod_2D(int base, int pow_k) { int r = 1; for (int i = 0; i < pow_k; i++) r = (r * base) % (2 * D_SUB); return r; }
static int galois_eval_idx(int k, int e) { int oe = (e * (2 * k + 1)) % (2 * D_SUB); if (oe < 0) oe += 2 * D_SUB; return (oe - 1) / 2; }
static std::vector<i64> apply_auto_coeff(const std::vector<i64>& s, int e) {
    std::vector<i64> out(D_SUB, 0);
    for (int j = 0; j < D_SUB; j++) { int ej = e * j; out[ej & (D_SUB - 1)] = ((ej / D_SUB) & 1) ? -s[j] : s[j]; }
    return out;
}

struct BridgeServerV2 {
    u32 q0, q1, q2, inv_q0_q1, inv_A_B, invU_A, invU_B;
    int max_n_cts, max_n_tok;
    NttTable h_nttD[3], h_nttN[3];
    DevNtt d_nttD[3];
    Ntt65k d_nttN[3];
    // ONLY PUBLIC SWITCHING KEYS (30.0 MB VRAM — ZERO sk, ZERO s_cf!):
    u32 *d_ksk_in, *d_ksk_back, *d_ksk_baby, *d_ksk_giant;
    int *d_baby_sk, *d_giant_sk, *d_ge_inv_perm;
    int baby_exp[B_ROT], giant_exp[G_ROT];
    cublasHandle_t cub;

    // Pre-allocated workspace (ZERO cudaMalloc/cudaFree during inference!)
    u32 *d_oc0A, *d_oc0B, *d_d0A, *d_d0B, *d_d0U, *d_d1A, *d_d1B, *d_d1U;
    u32 *d_rbA, *d_rbB, *d_rbU, *d_raA, *d_raB, *d_raU;
    u32 *d_cf0A, *d_cf0B, *d_cf1A, *d_cf1B;
    u32 *d_b0A, *d_b0B, *d_b1A, *d_b1B;           // [B_ROT, max_n_tok, D]
    u32 *d_brbA, *d_brbB, *d_brbU, *d_braA, *d_braB, *d_braU; // [B_ROT, max_n_tok, D]
    u32 *d_g0A, *d_g0B, *d_g1A, *d_g1B;           // [G_ROT, max_n_tok, D]
    u32 *d_gd0B, *d_gd0U, *d_gd1A, *d_gd1U;       // [G_ROT, max_n_tok, D]
    u32 *d_yo0A, *d_yo0B, *d_yo1A, *d_yo1B;       // [max_n_tok, D]
    u32 *d_dm0A, *d_dm0B, *d_dm1A, *d_dm1B, *d_tmpN; // [max_n_cts, N_BIG]
    // TC & weight unpack workspace (reused per block; d_XdA/d_XdB hoisted across 1->M outputs!)
    u32 *d_WpolyA, *d_WpolyB;                    // [4096, 4096]
    u32 *d_Xtc, *d_Ytc;
    i8 *d_WdA, *d_WdB, *d_XdA, *d_XdB;
    i32 *d_C;
    // Double-buffered async pinned-host weight streaming!
    i16 *d_wlo_stage[2];
    i8  *d_whi_stage[2];
    cudaStream_t copy_st;
    cudaEvent_t  copy_ev[2];
    cudaEvent_t  comp_ev[2];
};

static void upload_nttD(const NttTable& h, DevNtt& d) {
    d.p = h.p; d.inv_n = h.inv_n;
    auto up = [&](const std::vector<u32>& v, u32*& ptr) { CK(cudaMalloc(&ptr, v.size() * 4)); CK(cudaMemcpy(ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); };
    up(h.psi_pows, d.psi_pows); up(h.inv_psi_pows, d.inv_psi_pows);
    up(h.w_fwd, d.w_fwd); up(h.w_inv, d.w_inv); up(h.odd_eval, d.odd_eval);
}
static void upload_nttN(const NttTable& h, Ntt65k& d) {
    d.p = h.p; d.inv_n = h.inv_n;
    auto up = [&](const std::vector<u32>& v, u32*& ptr) { CK(cudaMalloc(&ptr, v.size() * 4)); CK(cudaMemcpy(ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); };
    up(h.psi_pows, d.psi_pows); up(h.inv_psi_pows, d.inv_psi_pows);
    up(h.w_fwd, d.w_fwd); up(h.w_inv, d.w_inv);
}

static void unpack_orbits_block_internal(BridgeServerV2* srv, const i16* d_lo, const i8* d_hi, int is_i16, cudaStream_t st) {
    size_t sz = size_t(G_ROT) * B_ROT * D_SUB;
    orbits_unpack_perm_kernel<<<(sz + 255) / 256, 256, 0, st>>>(d_lo, d_hi, is_i16, srv->d_ge_inv_perm, srv->d_WpolyA, srv->d_WpolyB);
    ntt_batch_kernel<<<G_ROT * B_ROT, 512, 0, st>>>(srv->d_WpolyA, G_ROT * B_ROT, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<G_ROT * B_ROT, 512, 0, st>>>(srv->d_WpolyB, G_ROT * B_ROT, 1, srv->d_nttD[1]);
    dim3 blk(32, 32), grd(D_SUB / 32, D_SUB / 32);
    transpose_split_w_kernel<<<grd, blk, 0, st>>>(srv->d_WpolyA, srv->d_WdA, CF_A);
    transpose_split_w_kernel<<<grd, blk, 0, st>>>(srv->d_WpolyB, srv->d_WdB, CF_B0);
}

static void run_ks_in_and_baby(
    BridgeServerV2* srv, const u32* d_in_base, u64 in_ct_stride, u64 in_part_stride,
    int n_cts, cudaStream_t st
) {
    int n_tok = n_cts * T_COS;
    size_t sz_tok = size_t(n_tok) * D_SUB;
    // 1. narrow_ms + split_cosets directly from n32sph CtBuf on GPU
    ctbuf_narrow_split_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        d_in_base, in_ct_stride, in_part_stride,
        srv->d_oc0A, srv->d_oc0B,
        srv->d_d0A, srv->d_d0B, srv->d_d0U,
        srv->d_d1A, srv->d_d1B, srv->d_d1U,
        srv->q0, srv->q1, srv->inv_q0_q1, n_cts);
    // 2. NTT digits -> KS_IN dot -> INTT -> div_p -> coeff-domain s_cf cts (cf0, cf1)
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0A, n_tok, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0B, n_tok, 1, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0U, n_tok, 1, srv->d_nttD[2]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1A, n_tok, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1B, n_tok, 1, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1U, n_tok, 1, srv->d_nttD[2]);
    ks_in_dot_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        srv->d_d0A, srv->d_d0B, srv->d_d0U, srv->d_d1A, srv->d_d1B, srv->d_d1U, srv->d_ksk_in,
        srv->d_nttD[0].odd_eval, srv->d_nttD[1].odd_eval, srv->d_nttD[2].odd_eval,
        srv->d_rbA, srv->d_rbB, srv->d_rbU, srv->d_raA, srv->d_raB, srv->d_raU, n_cts);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbA, n_tok, 0, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbB, n_tok, 0, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbU, n_tok, 0, srv->d_nttD[2]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raA, n_tok, 0, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raB, n_tok, 0, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raU, n_tok, 0, srv->d_nttD[2]);
    div_p_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        srv->d_rbA, srv->d_rbB, srv->d_rbU, srv->d_raA, srv->d_raB, srv->d_raU,
        srv->d_oc0A, srv->d_oc0B, srv->d_cf0A, srv->d_cf0B, srv->d_cf1A, srv->d_cf1B,
        srv->invU_A, srv->invU_B, n_tok, D_SUB);

    // 3. FAST BABY: digit decomp ONCE (in coeff domain!) -> 6 NTTs ONCE -> 1-kernel all-64 baby dot -> moddown_ntt!
    coeff_to_digits_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        srv->d_cf1A, srv->d_cf1B, srv->d_d0A, srv->d_d0B, srv->d_d0U, srv->d_d1A, srv->d_d1B, srv->d_d1U, n_tok);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_cf0A, n_tok, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_cf0B, n_tok, 1, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0A, n_tok, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0B, n_tok, 1, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d0U, n_tok, 1, srv->d_nttD[2]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1A, n_tok, 1, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1B, n_tok, 1, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_d1U, n_tok, 1, srv->d_nttD[2]);

    // b=0 (identity) goes directly into d_b0/d_b1[0] (d0A == NTT_A(cf1A), d1B == NTT_B(cf1B)!)
    CK(cudaMemcpyAsync(srv->d_b0A, srv->d_cf0A, sz_tok * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(srv->d_b0B, srv->d_cf0B, sz_tok * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(srv->d_b1A, srv->d_d0A,  sz_tok * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(srv->d_b1B, srv->d_d1B,  sz_tok * 4, cudaMemcpyDeviceToDevice, st));

    // b=1..63 in ONE single key-reused kernel!
    baby_d2_all_kernel<<<dim3(D_SUB / 256, B_ROT), 256, 0, st>>>(
        srv->d_d0A, srv->d_d0B, srv->d_d0U, srv->d_d1A, srv->d_d1B, srv->d_d1U,
        srv->d_ksk_baby, srv->d_baby_sk,
        srv->d_brbA, srv->d_brbB, srv->d_brbU, srv->d_braA, srv->d_braB, srv->d_braU, n_tok);

    // ModDown in NTT domain for b=1..63 (offset by n_tok!)
    int n_b1 = (B_ROT - 1) * n_tok;
    moddown_ntt_kernel<<<n_b1, 512, 0, st>>>(
        srv->d_brbA + sz_tok, srv->d_brbB + sz_tok, srv->d_brbU + sz_tok,
        srv->d_cf0A, srv->d_cf0B, srv->d_baby_sk + D_SUB,
        srv->d_b0A + sz_tok, srv->d_b0B + sz_tok,
        srv->invU_A, srv->invU_B, n_b1, n_tok, srv->d_nttD[0], srv->d_nttD[1], srv->d_nttD[2]);
    moddown_ntt_kernel<<<n_b1, 512, 0, st>>>(
        srv->d_braA + sz_tok, srv->d_braB + sz_tok, srv->d_braU + sz_tok,
        nullptr, nullptr, nullptr,
        srv->d_b1A + sz_tok, srv->d_b1B + sz_tok,
        srv->invU_A, srv->invU_B, n_b1, n_tok, srv->d_nttD[0], srv->d_nttD[1], srv->d_nttD[2]);

    // Hoisted pack + 7-bit split of baby inputs ONCE into d_XdA, d_XdB (reused across ALL M outputs in 1->M!)
    size_t szX = size_t(D_SUB) * (2 * n_tok) * B_ROT;
    pack_baby_for_tc_kernel<<<(szX + 255) / 256, 256, 0, st>>>(srv->d_b0A, srv->d_b1A, srv->d_Xtc, n_tok, B_ROT);
    split_x_rev_b<<<(szX + 255) / 256, 256, 0, st>>>(srv->d_Xtc, srv->d_XdA, D_SUB, 2 * n_tok, B_ROT, CF_A);
    pack_baby_for_tc_kernel<<<(szX + 255) / 256, 256, 0, st>>>(srv->d_b0B, srv->d_b1B, srv->d_Xtc, n_tok, B_ROT);
    split_x_rev_b<<<(szX + 255) / 256, 256, 0, st>>>(srv->d_Xtc, srv->d_XdB, D_SUB, 2 * n_tok, B_ROT, CF_B0);
}

static void run_tc_block(BridgeServerV2* srv, int n_tok, int accum_giant, cudaStream_t st) {
    CB(cublasSetStream(srv->cub, st));
    size_t szY = size_t(D_SUB) * (2 * n_tok) * G_ROT;
    auto tc_p = [&](const i8* dWd, const i8* dXd, u32* g0, u32* g1, u32 p) {
        i32 alpha = 1, beta = 0;
        for (int k_exp = 0; k_exp < 7; k_exp++) {
            int w_off = (k_exp <= 3) ? 0 : (k_exp - 3) * B_ROT;
            int x_off = (k_exp <= 3) ? (3 - k_exp) * B_ROT : 0;
            int k_eff = (k_exp <= 3) ? (k_exp + 1) * B_ROT : (7 - k_exp) * B_ROT;
            CB(cublasGemmStridedBatchedEx(
                srv->cub, CUBLAS_OP_T, CUBLAS_OP_N,
                G_ROT, 2 * n_tok, k_eff, &alpha,
                dWd + w_off, CUDA_R_8I, 4 * B_ROT, size_t(G_ROT) * 4 * B_ROT,
                dXd + x_off, CUDA_R_8I, 4 * B_ROT, size_t(2 * n_tok) * 4 * B_ROT,
                &beta, srv->d_C + size_t(k_exp) * szY, CUDA_R_32I, G_ROT, size_t(G_ROT) * 2 * n_tok,
                D_SUB, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        recomb_tile_b<<<(szY + 255) / 256, 256, 0, st>>>(srv->d_C, srv->d_Ytc, szY, p);
        unpack_tc_to_giant_kernel<<<(szY + 255) / 256, 256, 0, st>>>(srv->d_Ytc, g0, g1, n_tok, G_ROT, accum_giant, p);
    };
    tc_p(srv->d_WdA, srv->d_XdA, srv->d_g0A, srv->d_g1A, CF_A);
    tc_p(srv->d_WdB, srv->d_XdB, srv->d_g0B, srv->d_g1B, CF_B0);
}

static void run_giant_and_ks_back(
    BridgeServerV2* srv, u32* d_out_base, u64 out_ct_stride, u64 out_part_stride,
    int n_cts, int out_limbs, cudaStream_t st
) {
    int n_tok = n_cts * T_COS;
    size_t sz_tok = size_t(n_tok) * D_SUB;
    size_t sz_big = size_t(n_cts) * N_BIG;
    // 1. Decomp g1[1..63] directly in NTT domain (6 NTTs/poly, skip g=0!)
    int n_g1 = (G_ROT - 1) * n_tok;
    decomp_ntt_kernel<<<n_g1, 512, 0, st>>>(
        srv->d_g1A + sz_tok, srv->d_g1B + sz_tok,
        srv->d_gd0B + sz_tok, srv->d_gd0U + sz_tok,
        srv->d_gd1A + sz_tok, srv->d_gd1U + sz_tok,
        n_g1, srv->d_nttD[0], srv->d_nttD[1], srv->d_nttD[2]);
    // 2. Sum ALL 64 giants in ONE kernel!
    giant_d2_sum_kernel<<<dim3(D_SUB / 256, n_tok), 256, 0, st>>>(
        srv->d_g0A, srv->d_g0B, srv->d_g1A, srv->d_g1B,
        srv->d_gd0B, srv->d_gd0U, srv->d_gd1A, srv->d_gd1U,
        srv->d_ksk_giant, srv->d_giant_sk,
        srv->d_oc0A, srv->d_oc0B,
        srv->d_rbA, srv->d_rbB, srv->d_rbU,
        srv->d_raA, srv->d_raB, srv->d_raU, n_tok);
    // 3. INTT ONLY the n_tok=128 summed outputs -> coeff-domain div_p!
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_oc0A, n_tok, 0, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_oc0B, n_tok, 0, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbA,  n_tok, 0, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbB,  n_tok, 0, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_rbU,  n_tok, 0, srv->d_nttD[2]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raA,  n_tok, 0, srv->d_nttD[0]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raB,  n_tok, 0, srv->d_nttD[1]);
    ntt_batch_kernel<<<n_tok, 512, 0, st>>>(srv->d_raU,  n_tok, 0, srv->d_nttD[2]);
    div_p_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        srv->d_rbA, srv->d_rbB, srv->d_rbU, srv->d_raA, srv->d_raB, srv->d_raU,
        srv->d_oc0A, srv->d_oc0B, srv->d_yo0A, srv->d_yo0B, srv->d_yo1A, srv->d_yo1B,
        srv->invU_A, srv->invU_B, n_tok, D_SUB);

    // 4. KS_BACK (s_cf(X^16) -> sk(X)) + land_ms directly into n32sph CtBuf on GPU!
    merge_cosets_kernel<<<(sz_tok + 255) / 256, 256, 0, st>>>(
        srv->d_yo0A, srv->d_yo0B, srv->d_yo1A, srv->d_yo1B,
        srv->d_dm0A, srv->d_dm0B,
        srv->d_d0A, srv->d_d0B, srv->d_d0U, srv->d_d1A, srv->d_d1B, srv->d_d1U, n_cts);
    launch_ntt65k(srv->d_d0A, srv->d_tmpN, n_cts, 1, srv->d_nttN[0], st);
    launch_ntt65k(srv->d_d0B, srv->d_tmpN, n_cts, 1, srv->d_nttN[1], st);
    launch_ntt65k(srv->d_d0U, srv->d_tmpN, n_cts, 1, srv->d_nttN[2], st);
    launch_ntt65k(srv->d_d1A, srv->d_tmpN, n_cts, 1, srv->d_nttN[0], st);
    launch_ntt65k(srv->d_d1B, srv->d_tmpN, n_cts, 1, srv->d_nttN[1], st);
    launch_ntt65k(srv->d_d1U, srv->d_tmpN, n_cts, 1, srv->d_nttN[2], st);
    ks_1key_dot_kernel<<<(sz_big + 255) / 256, 256, 0, st>>>(
        srv->d_d0A, srv->d_d0B, srv->d_d0U, srv->d_d1A, srv->d_d1B, srv->d_d1U, srv->d_ksk_back,
        srv->d_rbA, srv->d_rbB, srv->d_rbU, srv->d_raA, srv->d_raB, srv->d_raU, n_cts, N_BIG);
    launch_ntt65k(srv->d_rbA, srv->d_tmpN, n_cts, 0, srv->d_nttN[0], st);
    launch_ntt65k(srv->d_rbB, srv->d_tmpN, n_cts, 0, srv->d_nttN[1], st);
    launch_ntt65k(srv->d_rbU, srv->d_tmpN, n_cts, 0, srv->d_nttN[2], st);
    launch_ntt65k(srv->d_raA, srv->d_tmpN, n_cts, 0, srv->d_nttN[0], st);
    launch_ntt65k(srv->d_raB, srv->d_tmpN, n_cts, 0, srv->d_nttN[1], st);
    launch_ntt65k(srv->d_raU, srv->d_tmpN, n_cts, 0, srv->d_nttN[2], st);
    div_p_kernel<<<(sz_big + 255) / 256, 256, 0, st>>>(
        srv->d_rbA, srv->d_rbB, srv->d_rbU, srv->d_raA, srv->d_raB, srv->d_raU,
        srv->d_dm0A, srv->d_dm0B, srv->d_dm0A, srv->d_dm0B, srv->d_dm1A, srv->d_dm1B,
        srv->invU_A, srv->invU_B, n_cts, N_BIG);
    ctbuf_land_ms_kernel<<<(sz_big + 255) / 256, 256, 0, st>>>(
        srv->d_dm0A, srv->d_dm0B, srv->d_dm1A, srv->d_dm1B,
        d_out_base, out_ct_stride, out_part_stride,
        srv->inv_A_B, srv->q0, srv->q1, srv->q2, out_limbs, n_cts);
}

extern "C" {

// Offline client keygen -> returns opaque BridgeServerV2 with ONLY public switching keys (30 MB) + pre-allocated workspace!
void* cf_v2_keygen(const int64_t* sk_big, u32 q0, u32 q1, u32 q2, uint64_t seed, int max_n_cts) {
    auto* srv = new BridgeServerV2();
    srv->q0 = q0; srv->q1 = q1; srv->q2 = q2;
    srv->max_n_cts = max_n_cts; srv->max_n_tok = max_n_cts * T_COS;
    srv->inv_q0_q1 = inv_m(q0 % q1, q1);
    srv->inv_A_B = inv_m(CF_A % CF_B0, CF_B0);
    srv->invU_A = inv_m(CF_U % CF_A, CF_A);
    srv->invU_B = inv_m(CF_U % CF_B0, CF_B0);
    const u32 ps[3] = {CF_A, CF_B0, CF_U};
    for (int l = 0; l < 3; l++) {
        srv->h_nttD[l].init(ps[l], D_SUB);
        srv->h_nttN[l].init(ps[l], N_BIG);
        upload_nttD(srv->h_nttD[l], srv->d_nttD[l]);
        upload_nttN(srv->h_nttN[l], srv->d_nttN[l]);
    }
    CB(cublasCreate(&srv->cub));

    // Galois eval perm tables + Orbits inverse giant perm tables
    std::vector<int> b_sk(B_ROT * D_SUB), g_sk(G_ROT * D_SUB), ge_inv_p(G_ROT * D_SUB);
    for (int b = 0; b < B_ROT; b++) {
        srv->baby_exp[b] = exp_mod_2D(5, b);
        for (int k = 0; k < D_SUB; k++) b_sk[b * D_SUB + k] = galois_eval_idx(k, srv->baby_exp[b]);
    }
    for (int g = 0; g < G_ROT; g++) {
        int sg = g / 32, gg = g % 32;
        int e = exp_mod_2D(5, B_ROT * gg);
        if (sg) e = (2 * D_SUB - e) % (2 * D_SUB);
        srv->giant_exp[g] = e;
        for (int k = 0; k < D_SUB; k++) g_sk[g * D_SUB + k] = galois_eval_idx(k, e);
        int e_inv = 0;
        for (int x = 1; x < 2 * D_SUB; x += 2) if ((x * e) % (2 * D_SUB) == 1) { e_inv = x; break; }
        for (int j = 0; j < D_SUB; j++) {
            int ej = e_inv * j; int dj = ej & (D_SUB - 1); int neg = (ej / D_SUB) & 1;
            ge_inv_p[g * D_SUB + dj] = (neg << 16) | j;
        }
    }
    CK(cudaMalloc(&srv->d_baby_sk, b_sk.size() * 4)); CK(cudaMemcpy(srv->d_baby_sk, b_sk.data(), b_sk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&srv->d_giant_sk, g_sk.size() * 4)); CK(cudaMemcpy(srv->d_giant_sk, g_sk.data(), g_sk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&srv->d_ge_inv_perm, ge_inv_p.size() * 4)); CK(cudaMemcpy(srv->d_ge_inv_perm, ge_inv_p.data(), ge_inv_p.size() * 4, cudaMemcpyHostToDevice));

    // Client samples fresh independent ternary s_cf — NEVER stored on server!
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> tern(-1, 1);
    std::vector<i64> s_cf(D_SUB);
    for (int i = 0; i < D_SUB; i++) s_cf[i] = tern(rng);
    std::vector<std::vector<u32>> s_cf_ev(3, std::vector<u32>(D_SUB)), sk_big_ev(3, std::vector<u32>(N_BIG));
    for (int l = 0; l < 3; l++) {
        for (int i = 0; i < D_SUB; i++) s_cf_ev[l][i] = smod_m(s_cf[i], ps[l]);
        srv->h_nttD[l].fwd(s_cf_ev[l].data());
        for (int i = 0; i < N_BIG; i++) sk_big_ev[l][i] = smod_m(sk_big[i], ps[l]);
        srv->h_nttN[l].fwd(sk_big_ev[l].data());
    }
    std::vector<NttTable> vD = {srv->h_nttD[0], srv->h_nttD[1], srv->h_nttD[2]};
    std::vector<NttTable> vN = {srv->h_nttN[0], srv->h_nttN[1], srv->h_nttN[2]};

    size_t sz_kin = size_t(T_COS) * 2 * 2 * 3 * D_SUB;
    std::vector<u32> h_kin(sz_kin);
    for (int u = 0; u < T_COS; u++) {
        std::vector<i64> su(D_SUB);
        for (int j = 0; j < D_SUB; j++) su[j] = sk_big[u + j * T_COS];
        gen_dnum2_ksk(su, s_cf_ev, vD, rng, h_kin.data() + size_t(u) * 2 * 2 * 3 * D_SUB);
    }
    CK(cudaMalloc(&srv->d_ksk_in, sz_kin * 4)); CK(cudaMemcpy(srv->d_ksk_in, h_kin.data(), sz_kin * 4, cudaMemcpyHostToDevice));

    size_t sz_kbk = size_t(2) * 2 * 3 * N_BIG;
    std::vector<u32> h_kbk(sz_kbk);
    std::vector<i64> s_cf_emb(N_BIG, 0);
    for (int j = 0; j < D_SUB; j++) s_cf_emb[j * T_COS] = s_cf[j];
    gen_dnum2_ksk(s_cf_emb, sk_big_ev, vN, rng, h_kbk.data());
    CK(cudaMalloc(&srv->d_ksk_back, sz_kbk * 4)); CK(cudaMemcpy(srv->d_ksk_back, h_kbk.data(), sz_kbk * 4, cudaMemcpyHostToDevice));

    size_t sz_kr = size_t(B_ROT) * 2 * 2 * 3 * D_SUB;
    std::vector<u32> h_kb(sz_kr), h_kg(sz_kr);
    for (int b = 0; b < B_ROT; b++) gen_dnum2_ksk(apply_auto_coeff(s_cf, srv->baby_exp[b]), s_cf_ev, vD, rng, h_kb.data() + size_t(b) * 2 * 2 * 3 * D_SUB);
    for (int g = 0; g < G_ROT; g++) gen_dnum2_ksk(apply_auto_coeff(s_cf, srv->giant_exp[g]), s_cf_ev, vD, rng, h_kg.data() + size_t(g) * 2 * 2 * 3 * D_SUB);
    CK(cudaMalloc(&srv->d_ksk_baby, sz_kr * 4)); CK(cudaMemcpy(srv->d_ksk_baby, h_kb.data(), sz_kr * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&srv->d_ksk_giant, sz_kr * 4)); CK(cudaMemcpy(srv->d_ksk_giant, h_kg.data(), sz_kr * 4, cudaMemcpyHostToDevice));

    // Pre-allocate ALL workspace once!
    size_t sz_big = size_t(max_n_cts) * N_BIG; // == sz_tok
    size_t sz_b = size_t(B_ROT) * sz_big;
    size_t sz_g = size_t(G_ROT) * sz_big;
    size_t szW = size_t(D_SUB) * G_ROT * B_ROT;
    size_t szX = size_t(D_SUB) * (2 * srv->max_n_tok) * B_ROT;
    size_t szY = size_t(D_SUB) * (2 * srv->max_n_tok) * G_ROT;

    auto alc = [](auto*& p, size_t n) { CK(cudaMalloc(&p, n * sizeof(*p))); };
    alc(srv->d_oc0A, sz_big); alc(srv->d_oc0B, sz_big);
    alc(srv->d_d0A, sz_big); alc(srv->d_d0B, sz_big); alc(srv->d_d0U, sz_big);
    alc(srv->d_d1A, sz_big); alc(srv->d_d1B, sz_big); alc(srv->d_d1U, sz_big);
    alc(srv->d_rbA, sz_big); alc(srv->d_rbB, sz_big); alc(srv->d_rbU, sz_big);
    alc(srv->d_raA, sz_big); alc(srv->d_raB, sz_big); alc(srv->d_raU, sz_big);
    alc(srv->d_cf0A, sz_big); alc(srv->d_cf0B, sz_big); alc(srv->d_cf1A, sz_big); alc(srv->d_cf1B, sz_big);
    alc(srv->d_b0A, sz_b); alc(srv->d_b0B, sz_b); alc(srv->d_b1A, sz_b); alc(srv->d_b1B, sz_b);
    alc(srv->d_brbA, sz_b); alc(srv->d_brbB, sz_b); alc(srv->d_brbU, sz_b);
    alc(srv->d_braA, sz_b); alc(srv->d_braB, sz_b); alc(srv->d_braU, sz_b);
    alc(srv->d_g0A, sz_g); alc(srv->d_g0B, sz_g); alc(srv->d_g1A, sz_g); alc(srv->d_g1B, sz_g);
    alc(srv->d_gd0B, sz_g); alc(srv->d_gd0U, sz_g); alc(srv->d_gd1A, sz_g); alc(srv->d_gd1U, sz_g);
    alc(srv->d_yo0A, sz_big); alc(srv->d_yo0B, sz_big); alc(srv->d_yo1A, sz_big); alc(srv->d_yo1B, sz_big);
    alc(srv->d_dm0A, sz_big); alc(srv->d_dm0B, sz_big); alc(srv->d_dm1A, sz_big); alc(srv->d_dm1B, sz_big);
    alc(srv->d_tmpN, sz_big);
    alc(srv->d_WpolyA, szW); alc(srv->d_WpolyB, szW);
    alc(srv->d_Xtc, szX); alc(srv->d_Ytc, szY);
    alc(srv->d_WdA, 4 * szW); alc(srv->d_WdB, 4 * szW); alc(srv->d_XdA, 4 * szX); alc(srv->d_XdB, 4 * szX); alc(srv->d_C, 7 * szY);
    for (int s = 0; s < 2; s++) {
        alc(srv->d_wlo_stage[s], szW);
        alc(srv->d_whi_stage[s], szW);
        CK(cudaEventCreateWithFlags(&srv->copy_ev[s], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&srv->comp_ev[s], cudaEventDisableTiming));
    }
    CK(cudaStreamCreateWithFlags(&srv->copy_st, cudaStreamNonBlocking));
    return (void*)srv;
}

void cf_v2_free(void* handle) {
    if (!handle) return;
    auto* srv = (BridgeServerV2*)handle;
    for (int l = 0; l < 3; l++) {
        cudaFree(srv->d_nttD[l].psi_pows); cudaFree(srv->d_nttD[l].inv_psi_pows);
        cudaFree(srv->d_nttD[l].w_fwd); cudaFree(srv->d_nttD[l].w_inv); cudaFree(srv->d_nttD[l].odd_eval);
        cudaFree(srv->d_nttN[l].psi_pows); cudaFree(srv->d_nttN[l].inv_psi_pows);
        cudaFree(srv->d_nttN[l].w_fwd); cudaFree(srv->d_nttN[l].w_inv);
    }
    cudaFree(srv->d_ksk_in); cudaFree(srv->d_ksk_back); cudaFree(srv->d_ksk_baby); cudaFree(srv->d_ksk_giant);
    cudaFree(srv->d_baby_sk); cudaFree(srv->d_giant_sk); cudaFree(srv->d_ge_inv_perm);
    cudaFree(srv->d_oc0A); cudaFree(srv->d_oc0B);
    cudaFree(srv->d_d0A); cudaFree(srv->d_d0B); cudaFree(srv->d_d0U);
    cudaFree(srv->d_d1A); cudaFree(srv->d_d1B); cudaFree(srv->d_d1U);
    cudaFree(srv->d_rbA); cudaFree(srv->d_rbB); cudaFree(srv->d_rbU);
    cudaFree(srv->d_raA); cudaFree(srv->d_raB); cudaFree(srv->d_raU);
    cudaFree(srv->d_cf0A); cudaFree(srv->d_cf0B); cudaFree(srv->d_cf1A); cudaFree(srv->d_cf1B);
    cudaFree(srv->d_b0A); cudaFree(srv->d_b0B); cudaFree(srv->d_b1A); cudaFree(srv->d_b1B);
    cudaFree(srv->d_brbA); cudaFree(srv->d_brbB); cudaFree(srv->d_brbU);
    cudaFree(srv->d_braA); cudaFree(srv->d_braB); cudaFree(srv->d_braU);
    cudaFree(srv->d_g0A); cudaFree(srv->d_g0B); cudaFree(srv->d_g1A); cudaFree(srv->d_g1B);
    cudaFree(srv->d_gd0B); cudaFree(srv->d_gd0U); cudaFree(srv->d_gd1A); cudaFree(srv->d_gd1U);
    cudaFree(srv->d_yo0A); cudaFree(srv->d_yo0B); cudaFree(srv->d_yo1A); cudaFree(srv->d_yo1B);
    cudaFree(srv->d_dm0A); cudaFree(srv->d_dm0B); cudaFree(srv->d_dm1A); cudaFree(srv->d_dm1B);
    cudaFree(srv->d_tmpN);
    cudaFree(srv->d_WpolyA); cudaFree(srv->d_WpolyB);
    cudaFree(srv->d_Xtc); cudaFree(srv->d_Ytc); cudaFree(srv->d_WdA); cudaFree(srv->d_WdB); cudaFree(srv->d_XdA); cudaFree(srv->d_XdB); cudaFree(srv->d_C);
    for (int s = 0; s < 2; s++) {
        cudaFree(srv->d_wlo_stage[s]);
        cudaFree(srv->d_whi_stage[s]);
        cudaEventDestroy(srv->copy_ev[s]);
        cudaEventDestroy(srv->comp_ev[s]);
    }
    cudaStreamDestroy(srv->copy_st);
    cublasDestroy(srv->cub);
    delete srv;
}

// Execute 1-input -> N_out-output Orbits(4096,1,1) projection directly on GPU CtBufs (QKV: 1->2, O: 1->1, GU: 1->7)!
// `w_lo_ptrs[o]` & `w_hi_ptrs[o]` can be HOST (pinned -> async double-buffered!) or DEVICE pointers (`weights_on_gpu`).
int cf_v2_exec_1_to_M(
    void* handle,
    const u32* d_in_base, u64 in_ct_stride, u64 in_part_stride, int n_cts,
    u32* const* d_out_bases, u64 out_ct_stride, u64 out_part_stride, int n_out_blocks, int out_limbs,
    const i16* const* w_lo_ptrs, const i8* const* w_hi_ptrs, const int* is_i16_arr, int weights_on_gpu,
    void* stream_ptr
) {
    auto* srv = (BridgeServerV2*)handle;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    int n_tok = n_cts * T_COS;
    size_t szW = size_t(G_ROT) * B_ROT * D_SUB;
    auto start_copy = [&](int idx, int buf) {
        int blk_i16 = is_i16_arr ? is_i16_arr[idx] : 0;
        CK(cudaMemcpyAsync(srv->d_wlo_stage[buf], w_lo_ptrs[idx], szW * 2, cudaMemcpyHostToDevice, srv->copy_st));
        if (!blk_i16 && w_hi_ptrs && w_hi_ptrs[idx]) {
            CK(cudaMemcpyAsync(srv->d_whi_stage[buf], w_hi_ptrs[idx], szW, cudaMemcpyHostToDevice, srv->copy_st));
        }
        CK(cudaEventRecord(srv->copy_ev[buf], srv->copy_st));
    };
    if (!weights_on_gpu && n_out_blocks > 0) {
        start_copy(0, 0);
    }
    // Shared KS_IN + BABY + hoisted baby TC pack/split ONCE across ALL n_out_blocks!
    run_ks_in_and_baby(srv, d_in_base, in_ct_stride, in_part_stride, n_cts, st);
    for (int o = 0; o < n_out_blocks; o++) {
        int blk_i16 = is_i16_arr ? is_i16_arr[o] : 0;
        const i16* dlo = w_lo_ptrs[o];
        const i8* dhi = w_hi_ptrs ? w_hi_ptrs[o] : nullptr;
        if (!weights_on_gpu) {
            int cur = o & 1;
            CK(cudaStreamWaitEvent(st, srv->copy_ev[cur], 0));
            dlo = srv->d_wlo_stage[cur];
            dhi = (!blk_i16 && dhi) ? srv->d_whi_stage[cur] : nullptr;
            if (o + 1 < n_out_blocks) {
                int nxt = (o + 1) & 1;
                if (o >= 1) CK(cudaStreamWaitEvent(srv->copy_st, srv->comp_ev[nxt], 0));
                start_copy(o + 1, nxt);
            }
        }
        unpack_orbits_block_internal(srv, dlo, dhi, blk_i16, st);
        if (!weights_on_gpu) {
            CK(cudaEventRecord(srv->comp_ev[o & 1], st));
        }
        run_tc_block(srv, n_tok, 0, st);
        run_giant_and_ks_back(srv, d_out_bases[o], out_ct_stride, out_part_stride, n_cts, out_limbs, st);
    }
    return 0;
}

// Execute N_in-input -> 1-output Orbits(4096,1,1) projection directly on GPU CtBufs (D: 4->1)!
// Accumulates all N_in blocks in giant NTT space so GIANT + KS_BACK run ONLY ONCE!
int cf_v2_exec_M_to_1(
    void* handle,
    const u32* const* d_in_bases, u64 in_ct_stride, u64 in_part_stride, int n_in_blocks, int n_cts,
    u32* d_out_base, u64 out_ct_stride, u64 out_part_stride, int out_limbs,
    const i16* const* w_lo_ptrs, const i8* const* w_hi_ptrs, const int* is_i16_arr, int weights_on_gpu,
    void* stream_ptr
) {
    auto* srv = (BridgeServerV2*)handle;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    int n_tok = n_cts * T_COS;
    size_t szW = size_t(G_ROT) * B_ROT * D_SUB;
    auto start_copy = [&](int idx, int buf) {
        int blk_i16 = is_i16_arr ? is_i16_arr[idx] : 0;
        CK(cudaMemcpyAsync(srv->d_wlo_stage[buf], w_lo_ptrs[idx], szW * 2, cudaMemcpyHostToDevice, srv->copy_st));
        if (!blk_i16 && w_hi_ptrs && w_hi_ptrs[idx]) {
            CK(cudaMemcpyAsync(srv->d_whi_stage[buf], w_hi_ptrs[idx], szW, cudaMemcpyHostToDevice, srv->copy_st));
        }
        CK(cudaEventRecord(srv->copy_ev[buf], srv->copy_st));
    };
    if (!weights_on_gpu && n_in_blocks > 0) {
        start_copy(0, 0);
    }
    for (int ib = 0; ib < n_in_blocks; ib++) {
        int blk_i16 = is_i16_arr ? is_i16_arr[ib] : 0;
        run_ks_in_and_baby(srv, d_in_bases[ib], in_ct_stride, in_part_stride, n_cts, st);
        const i16* dlo = w_lo_ptrs[ib];
        const i8* dhi = w_hi_ptrs ? w_hi_ptrs[ib] : nullptr;
        if (!weights_on_gpu) {
            int cur = ib & 1;
            CK(cudaStreamWaitEvent(st, srv->copy_ev[cur], 0));
            dlo = srv->d_wlo_stage[cur];
            dhi = (!blk_i16 && dhi) ? srv->d_whi_stage[cur] : nullptr;
            if (ib + 1 < n_in_blocks) {
                int nxt = (ib + 1) & 1;
                if (ib >= 1) CK(cudaStreamWaitEvent(srv->copy_st, srv->comp_ev[nxt], 0));
                start_copy(ib + 1, nxt);
            }
        }
        unpack_orbits_block_internal(srv, dlo, dhi, blk_i16, st);
        if (!weights_on_gpu) {
            CK(cudaEventRecord(srv->comp_ev[ib & 1], st));
        }
        run_tc_block(srv, n_tok, ib > 0 ? 1 : 0, st);
    }
    run_giant_and_ks_back(srv, d_out_base, out_ct_stride, out_part_stride, n_cts, out_limbs, st);
    return 0;
}

// Pinned host allocation for zero-VRAM, zero-stall async Orbits weight streaming!
int cf_v2_alloc_pinned_block(const i16* h_lo, const i8* h_hi, int is_i16, i16** p_lo_out, i8** p_hi_out) {
    size_t szW = size_t(G_ROT) * B_ROT * D_SUB;
    i16* plo = nullptr;
    i8* phi = nullptr;
    CK(cudaHostAlloc(&plo, szW * 2, cudaHostAllocDefault));
    memcpy(plo, h_lo, szW * 2);
    if (!is_i16 && h_hi) {
        CK(cudaHostAlloc(&phi, szW, cudaHostAllocDefault));
        memcpy(phi, h_hi, szW);
    }
    *p_lo_out = plo;
    *p_hi_out = phi;
    return 0;
}

void cf_v2_free_pinned_block(i16* p_lo, i8* p_hi) {
    if (p_lo) cudaFreeHost(p_lo);
    if (p_hi) cudaFreeHost(p_hi);
}

__global__ void scale_ntt_3limbs_kernel(u32* __restrict__ base, u64 part_stride, u32 q0, u32 q1, u32 q2, u32 k0, u32 k1, u32 k2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BIG) return;
    u32 qs[3] = {q0, q1, q2};
    u32 ks[3] = {k0, k1, k2};
    for (int part = 0; part < 2; part++) {
        u32* p = base + size_t(part) * part_stride;
        for (int r = 0; r < 3; r++) {
            u64 v = u64(p[r * N_BIG + i]) * u64(ks[r]);
            p[r * N_BIG + i] = u32(v % u64(qs[r]));
        }
    }
}

int cf_v2_scale_ntt_3limbs_gpu(u32* d_base, u64 part_stride, u32 q0, u32 q1, u32 q2, u64 k_int, void* stream_ptr) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    scale_ntt_3limbs_kernel<<<N_BIG / 256, 256, 0, st>>>(
        d_base, part_stride, q0, q1, q2,
        u32(k_int % q0), u32(k_int % q1), u32(k_int % q2));
    return 0;
}

int cf_v2_copy_compact_d2d(const u32* d_src, u64 src_part_stride, u32* d_dst, u64 dst_part_stride, int n_limbs, void* stream_ptr) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    size_t words = size_t(n_limbs) * N_BIG;
    CK(cudaMemcpyAsync(d_dst, d_src, words * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(d_dst + dst_part_stride, d_src + src_part_stride, words * 4, cudaMemcpyDeviceToDevice, st));
    return 0;
}

// Convenience helper for int32 Orbits weights (test/verification without splitting lo/hi externally)
int cf_v2_split_i32_to_i24(const i32* src, size_t n, i16* dst_lo, i8* dst_hi) {
    for (size_t i = 0; i < n; i++) {
        i32 v = src[i];
        uint16_t lo = uint16_t(v & 0xFFFF);
        i32 hi = (v - i32(lo)) >> 16;
        dst_lo[i] = i16(lo);
        dst_hi[i] = i8(hi);
    }
    return 0;
}

// Upload one Orbits(4096,1,1) weight block (16M entries: 32 MB i16 or 48 MB i24) to GPU VRAM once!
int cf_v2_upload_block(const i16* h_lo, const i8* h_hi, int is_i16, i16** d_lo_out, i8** d_hi_out) {
    size_t szW = size_t(G_ROT) * B_ROT * D_SUB;
    i16* dlo = nullptr;
    i8* dhi = nullptr;
    CK(cudaMalloc(&dlo, szW * 2));
    CK(cudaMemcpy(dlo, h_lo, szW * 2, cudaMemcpyHostToDevice));
    if (!is_i16 && h_hi) {
        CK(cudaMalloc(&dhi, szW));
        CK(cudaMemcpy(dhi, h_hi, szW, cudaMemcpyHostToDevice));
    }
    *d_lo_out = dlo;
    *d_hi_out = dhi;
    return 0;
}

void cf_v2_free_block(i16* d_lo, i8* d_hi) {
    if (d_lo) cudaFree(d_lo);
    if (d_hi) cudaFree(d_hi);
}

// Compact D2H / H2D copy of active 0..n_limbs-1 rows of a k=1 n32sph CtBuf (c0 and c1 contiguously)!
int cf_v2_save_compact_ct(const u32* d_base, u64 part_stride, int n_limbs, u32* h_dst, void* stream_ptr) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    size_t words = size_t(n_limbs) * N_BIG;
    CK(cudaMemcpyAsync(h_dst, d_base, words * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_dst + words, d_base + part_stride, words * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return 0;
}

int cf_v2_load_compact_ct(u32* d_base, u64 part_stride, int n_limbs, const u32* h_src, void* stream_ptr) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    size_t words = size_t(n_limbs) * N_BIG;
    CK(cudaMemcpyAsync(d_base, h_src, words * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_base + part_stride, h_src + words, words * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    return 0;
}

} // extern "C"
