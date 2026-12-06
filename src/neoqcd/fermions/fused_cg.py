"""Opt-in: one whole CG iteration of the half-lattice Wilson normal equation in one library call.

`fast.lean_cg` (and the complex64 inner solves of `mixed_precision_cg`) take a `step` hook, one loop
iteration after the convergence test: `fused_hmc.FusedCGStep` runs it as four hop launches (the
compiled hop of `fused.FusedHalfLatticeWilson`, each through its own Python wrapper) and three
linear-algebra kernels with two torch sums in between: about 10 launches and 200-260 us of host work
per iteration, which is more than the GPU work at 8^4 with a batch of 16 in complex64 (measured,
doc/fermions_solver_profile.md section 8). `FusedCGIteration` is the same hook with the whole
iteration launched from C in one ctypes call, in one of two forms of the linear algebra:

    la="split"  the arithmetic of FusedCGStep: A p by four hops, Re <p, A p>, alpha, x and r and
                |r|^2, beta and p, with the per-sample sums reduced on the device in a fixed order
                (deterministic) instead of by torch: equal to FusedCGStep to rounding (sum order);
    la="fused"  the same iteration with fewer passes over memory: the second hop writes y = D_hat p
                and the partial sums of |y|^2 = <p, A p> (exact identity, different rounding), the
                fourth hop does not store A p but updates r -= alpha A p in its epilogue with the
                partial sums of |r|^2, and one last pass does x += alpha p and p = r + beta p with the
                per-sample counters: 6 field passes of linear algebra instead of 11, 7 launches.

and one of two link formats:

    links="full"  the site-fastest ("soa") links of the operator, 18 reals per link;
    links="12"    the first two rows of every link matrix M_k (12 reals, site fastest), the third row
                  rebuilt in the kernel as det(M_k) conj(row 0 x row 1) (exact for a unitary M_k;
                  det(M_k) = +-1 is the time boundary phase, stored as one int8 per site for the two
                  time terms). A copy per operator and dtype, built after a check in torch that the
                  rebuilt row equals the stored one (1e-9 in complex128, 2e-5 in complex64): links
                  that fail it (not SU(3), e.g. Gaussian test links) are used in full, with one
                  RuntimeWarning. A third of the link traffic, the larger part of a hop, is saved.

The hop threads compute `cpt` colours of one site each (cpt = 1: the mapping of fused.py; cpt = N:
one thread per site). The step is used only when the `apply_normal` it receives is the `normal` of a
compiled `FusedHalfLatticeWilson` with the "soa" layout whose kernel target is the step's own;
otherwise it hands the iteration to its `fallback` (FusedCGStep in production), or returns None
(the torch body of lean_cg). The true residual of lean_cg, the restarts and the outer residuals of
mixed precision stay those of the operator itself (full links), so a solve with this step ends at
the same true residual as without it. Nothing here runs unless asked for
(`FusedMDHamiltonian(..., cg_kernel=...)`, `main_hmc.py --cg-kernel`).

Build, cache, devices and streams: as the other kernels (`fused.load_backend` with `_CGBackend`;
"cuda" with nvcc, "cpu" the host build of the same source, the CPU emulation of the tests).
"""

import ctypes
import warnings

import torch

from neoqcd.fermions import fused as _fused
from neoqcd.fermions.fast import HalfLatticeWilson
from neoqcd.fermions.fused import FusedHalfLatticeWilson

__all__ = [
    "CG_KERNELS",
    "CG_KERNEL_SOURCE",
    "FusedCGIteration",
    "make_cg_step",
    "load_cg_backend",
    "cg_backend_status",
    "compress_links",
    "uses_12_real_links",
    "hop",
    "bench_hop_variant",
]

# name -> (la, links, cpt); "step" is fused_hmc.FusedCGStep (three kernels per iteration, the default)
_VARIANTS = {
    "iter": ("split", "full", 1),
    "fused": ("fused", "full", 1),
    "iter12": ("split", "12", 1),
    "fused12": ("fused", "12", 1),
    "fused_c3": ("fused", "full", 0),     # cpt 0: one thread per site (cpt = N)
    "fused12_c3": ("fused", "12", 0),
    "iter12_c3": ("split", "12", 0),
}
CG_KERNELS = ("step",) + tuple(_VARIANTS)
_LAYOUT = {"full": 1, "12": 2}
_TOL12 = {torch.complex128: 1e-9, torch.complex64: 2e-5}
_DTYPES = {torch.complex128: (0, torch.float64), torch.complex64: (1, torch.float32)}
_THREADS = 128

CG_KERNEL_SOURCE = r"""
// neoqcd fused CG iteration of the half-lattice Wilson normal operator (fused_cg.py): one source for
// CUDA (nvcc) and the host (C++ compiler, the CPU emulation). Layouts: fused.py; links "soa"
// (BL, 2D, N, N, V2) or 12 reals (BL, 2D, 2, N, V2) with the int8 determinant of the time terms
// (BL, 2, V2) (k = 0 and k = D).
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CG_HD __host__ __device__ __forceinline__
#define CG_UNROLL _Pragma("unroll")
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
#define CG_GRID_CONSTANT __grid_constant__
#else
#define CG_GRID_CONSTANT
#endif
#else
#define CG_HD inline
#define CG_UNROLL
#endif

#define CG_THREADS 128
#define CG_WARPS (CG_THREADS / 32)
#define CG_MAX_TERMS 8
#define CG_MAX_HALF 2

template <typename T> struct alignas(2 * sizeof(T)) CgC { T re, im; };
template <typename T> CG_HD CgC<T> cg_make(T re, T im) { CgC<T> z; z.re = re; z.im = im; return z; }
template <typename T> CG_HD CgC<T> cg_add(CgC<T> a, CgC<T> b) { return cg_make<T>(a.re + b.re, a.im + b.im); }
template <typename T> CG_HD CgC<T> cg_sub(CgC<T> a, CgC<T> b) { return cg_make<T>(a.re - b.re, a.im - b.im); }
template <typename T> CG_HD CgC<T> cg_mul(CgC<T> a, CgC<T> b) {
    return cg_make<T>(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
template <typename T> CG_HD CgC<T> cg_conj(CgC<T> a) { return cg_make<T>(a.re, -a.im); }
template <typename T> CG_HD CgC<T> cg_scale(T s, CgC<T> a) { return cg_make<T>(s * a.re, s * a.im); }
template <typename T> CG_HD CgC<T> cg_coef(const double c[2]) { return cg_make<T>((T)c[0], (T)c[1]); }
template <typename T> CG_HD double cg_norm2(CgC<T> a) { return (double)a.re * (double)a.re + (double)a.im * (double)a.im; }

// spin tables of one hop direction (H or H^dagger: both coefficients negated, resolved on the host)
struct CgSpin {
    int32_t proj_perm[CG_MAX_TERMS][CG_MAX_HALF];
    double proj_coef[CG_MAX_TERMS][CG_MAX_HALF][2];
    int32_t rec_perm[CG_MAX_TERMS][CG_MAX_HALF];
    double rec_coef[CG_MAX_TERMS][CG_MAX_HALF][2];
};

// one hop: out = scale * H psi + add (epilogue 0); the same and the partial sums of |out|^2 (1);
// r -= alpha (scale * H psi + add) with alpha = rr / pAp and the partial sums of |r|^2, out not
// stored (2). Partial sums: one per block of CG_THREADS threads of one sample, partials[b * nblk + block].
struct CgHopArgs {
    void* out;
    const void* psi;
    const void* links;
    const int8_t* sign;
    const int32_t* nbr;
    const void* add;
    const void* scale;
    void* r;
    const void* rr;
    const double* pAp;
    double* partials;
    double tiny;
    int64_t batch, half_volume, link_batch_stride, scale_batch_stride, nblk;
    int32_t D, N, dtype, layout, cpt, epilogue, device, reserved;
    CgSpin spin;
};

// one CG iteration of fast.lean_cg after the convergence test (module docstring of fused_cg.py)
struct CgIterArgs {
    void* x;
    void* r;
    void* p;
    void* w;                 // scratch (B, V2, S, N): H_oe p, then H^dag_oe y
    void* y;                 // scratch: D_hat p
    void* Ap;                // scratch, la = 0 only
    const void* links0;      // links of target parity 0 (even) and 1 (odd)
    const void* links1;
    const int8_t* sign0;
    const int8_t* sign1;
    const int32_t* nbr0;
    const int32_t* nbr1;
    const void* scale;       // -kappa^2, (B or 1,) real
    const void* rr;          // (B,) real: |r|^2 entering (0 for a frozen sample)
    const void* target;      // (B,) real
    const uint8_t* conv_in;
    uint8_t* conv_out;
    void* rr_out;            // (B,) real: |r|^2 after the update
    int64_t* iterations;
    double* partials;        // (B, nblk)
    double* sums;            // (2, B): Re <p, A p>, then |r|^2 (double)
    double tiny;
    int64_t batch, half_volume, n, link_batch_stride, scale_batch_stride, nblk;
    int32_t D, N, dtype, layout, cpt, la, device, reserved;
    CgSpin spin[2];          // [0] H, [1] H^dagger
};

// ---- links: the N x cpt block M_k[a][c0 + cc] of one site ------------------------------------------
template <typename T, int K, int N, int LAYOUT, int CPT> struct CgLinks {
    static CG_HD void load(CgC<T> (&m)[N][CPT], const CgC<T>* L, const int8_t* sign, int k, int64_t i, int c0,
                           int64_t V2) {
        (void)sign;
        CG_UNROLL
        for (int col = 0; col < N; ++col) {
            CG_UNROLL
            for (int cc = 0; cc < CPT; ++cc) m[col][cc] = L[((int64_t)(k * N + col) * N + c0 + cc) * V2 + i];
        }
    }
};

// 12 reals (N = 3): rows 0 and 1 stored, row 2 = det(M) conj(row 0 x row 1), det(M) = +-1 (time terms)
template <typename T, int K, int CPT> struct CgLinks<T, K, 3, 2, CPT> {
    static CG_HD void load(CgC<T> (&m)[3][CPT], const CgC<T>* L, const int8_t* sign, int k, int64_t i, int c0,
                           int64_t V2) {
        CgC<T> r0[3], r1[3];
        CG_UNROLL
        for (int c = 0; c < 3; ++c) {
            r0[c] = L[((int64_t)(k * 2 + 0) * 3 + c) * V2 + i];
            r1[c] = L[((int64_t)(k * 2 + 1) * 3 + c) * V2 + i];
        }
        T det = (T)1;
        if (k == 0 || k == K / 2) det = (T)sign[(k == 0 ? 0 : 1) * V2 + i];
        CG_UNROLL
        for (int cc = 0; cc < CPT; ++cc) {
            const int c = c0 + cc;
            const int c1 = (c + 1) % 3, c2 = (c + 2) % 3;
            m[0][cc] = r0[c];
            m[1][cc] = r1[c];
            const CgC<T> cross = cg_sub(cg_mul(r0[c1], r1[c2]), cg_mul(r0[c2], r1[c1]));
            m[2][cc] = cg_scale<T>(det, cg_conj(cross));  // the third row
        }
    }
};

// ---- the hop of one thread: cpt colours c0.. of site i of sample b ------------------------------------
template <typename T, int D, int N, int LAYOUT, int CPT, int EPI>
CG_HD double cg_hop_thread(const CgHopArgs& a, int64_t b, int64_t tid) {
    constexpr int S = (D == 4) ? 4 : 2;
    constexpr int H = S / 2;
    constexpr int K = 2 * D;
    constexpr int NB = N / CPT;
    constexpr int LINK = (LAYOUT == 2) ? 2 * N : N * N;  // complex numbers per stored link
    typedef CgC<T> C;
    const int64_t V2 = a.half_volume;
    const int64_t i = tid / NB;
    const int c0 = (int)(tid % NB) * CPT;
    const int64_t lb = a.link_batch_stride == 0 ? 0 : b;
    const C* psi = static_cast<const C*>(a.psi) + b * V2 * (S * N);
    const C* links = static_cast<const C*>(a.links) + lb * a.link_batch_stride;
    const int8_t* sign = a.sign ? a.sign + lb * 2 * V2 : (const int8_t*)0;
    const int32_t* nbr = a.nbr + i * K;
    (void)LINK;
    C acc[S][CPT];
    CG_UNROLL
    for (int s = 0; s < S; ++s) {
        CG_UNROLL
        for (int cc = 0; cc < CPT; ++cc) acc[s][cc] = cg_make<T>(0, 0);
    }
    CG_UNROLL
    for (int k = 0; k < K; ++k) {
        const C* src = psi + (int64_t)nbr[k] * (S * N);  // neighbour 4-spinor (S, N)
        C h[H][N];                                        // its half spinor (projection 1 -+ gamma_mu)
        CG_UNROLL
        for (int col = 0; col < N; ++col) {
            CG_UNROLL
            for (int j = 0; j < H; ++j)
                h[j][col] = cg_add(src[j * N + col],
                                   cg_mul(cg_coef<T>(a.spin.proj_coef[k][j]), src[(H + a.spin.proj_perm[k][j]) * N + col]));
        }
        C m[N][CPT];
        CgLinks<T, K, N, LAYOUT, CPT>::load(m, links, sign, k, i, c0, V2);
        C chi[H][CPT];
        CG_UNROLL
        for (int j = 0; j < H; ++j) {
            CG_UNROLL
            for (int cc = 0; cc < CPT; ++cc) chi[j][cc] = cg_make<T>(0, 0);
        }
        CG_UNROLL
        for (int col = 0; col < N; ++col) {  // chi_c = sum_a h_a M[a][c]
            CG_UNROLL
            for (int j = 0; j < H; ++j) {
                CG_UNROLL
                for (int cc = 0; cc < CPT; ++cc) chi[j][cc] = cg_add(chi[j][cc], cg_mul(h[j][col], m[col][cc]));
            }
        }
        // reconstruction: upper j += chi_j; lower H + j += rec_coef[k][j] chi_{rec_perm[k][j]}
        CG_UNROLL
        for (int j = 0; j < H; ++j) {
            CG_UNROLL
            for (int cc = 0; cc < CPT; ++cc) {
                acc[j][cc] = cg_add(acc[j][cc], chi[j][cc]);
                const C sel = (a.spin.rec_perm[k][j] == 0) ? chi[0][cc] : chi[H - 1][cc];
                acc[H + j][cc] = cg_add(acc[H + j][cc], cg_mul(cg_coef<T>(a.spin.rec_coef[k][j]), sel));
            }
        }
    }
    const int64_t base = (b * V2 + i) * (S * N) + c0;
    const T sc = a.scale ? static_cast<const T*>(a.scale)[b * a.scale_batch_stride] : (T)1;
    const C* add = a.add ? static_cast<const C*>(a.add) + base : (const C*)0;
    T alpha = (T)0;
    if (EPI == 2) {
        const T pap = (T)a.pAp[b];
        alpha = pap > (T)a.tiny ? static_cast<const T*>(a.rr)[b] / pap : (T)0;
    }
    C* out = static_cast<C*>(EPI == 2 ? a.r : a.out) + base;
    double part = 0;
    CG_UNROLL
    for (int s = 0; s < S; ++s) {
        CG_UNROLL
        for (int cc = 0; cc < CPT; ++cc) {
            C v = cg_make<T>(sc * acc[s][cc].re, sc * acc[s][cc].im);
            if (add) v = cg_add(v, add[s * N + cc]);
            if (EPI == 2) {
                const C rv = cg_sub(out[s * N + cc], cg_scale(alpha, v));
                out[s * N + cc] = rv;
                part += cg_norm2(rv);
            } else {
                out[s * N + cc] = v;
                if (EPI == 1) part += cg_norm2(v);
            }
        }
    }
    return part;
}

// ---- linear algebra of one element e of sample b ---------------------------------------------------
// op 0: Re <p, Ap> (returned); 1: x += alpha p, r -= alpha Ap, |r|^2 (returned); 2: p = beta p + r;
// 3: x += alpha p, p = beta p + r. Ops 2 and 3: element 0 also writes the per-sample counters.
template <typename T, int OP>
CG_HD double cg_la_element(const CgIterArgs& a, int64_t b, int64_t e) {
    typedef CgC<T> C;
    const int64_t o = b * a.n + e;
    C* X = static_cast<C*>(a.x);
    C* R = static_cast<C*>(a.r);
    C* P = static_cast<C*>(a.p);
    const C* A = static_cast<const C*>(a.Ap);
    const T rr = static_cast<const T*>(a.rr)[b];
    if (OP == 0) return (double)P[o].re * (double)A[o].re + (double)P[o].im * (double)A[o].im;
    T alpha = (T)0;
    if (OP == 1 || OP == 3) {
        const T pap = (T)a.sums[b];
        alpha = pap > (T)a.tiny ? rr / pap : (T)0;
    }
    if (OP == 1) {
        X[o] = cg_add(X[o], cg_scale(alpha, P[o]));
        const C rv = cg_sub(R[o], cg_scale(alpha, A[o]));
        R[o] = rv;
        return cg_norm2(rv);
    }
    const T rn = (T)a.sums[a.batch + b];
    const T beta = rr > (T)a.tiny ? rn / rr : (T)0;
    const C pv = P[o];
    if (OP == 3) X[o] = cg_add(X[o], cg_scale(alpha, pv));
    P[o] = cg_add(cg_scale(beta, pv), R[o]);
    if (e == 0) {
        const uint8_t conv = a.conv_in[b];
        a.iterations[b] += conv ? 0 : 1;
        a.conv_out[b] = (uint8_t)(conv || rn <= static_cast<const T*>(a.target)[b]);
        static_cast<T*>(a.rr_out)[b] = rn;
    }
    return 0;
}

// ---- launches: CUDA kernels with fixed-order reductions, or host loops over the same indices -------
// The hop and linear-algebra kernels leave one partial sum per warp (CG_WARPS per block; no shared
// memory in the hop kernels, whose neighbour gathers rely on the L1 cache); cg_reduce_kernel adds a
// sample's partials in a fixed order.
#ifdef __CUDACC__
// fixed-order shuffle sum over the warp; lane 0 stores it (every lane of the warp must call it)
static __device__ __forceinline__ void cg_warp_partial(double part, double* dst) {
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    if ((threadIdx.x & 31) == 0) *dst = part;
}

// fixed-order tree sum of one value per thread of the block into *dst (every thread must call it)
static __device__ __forceinline__ void cg_block_sum(double part, double* dst) {
    __shared__ double sh[CG_THREADS];
    sh[threadIdx.x] = part;
    __syncthreads();
    for (int s = CG_THREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *dst = sh[0];
}

template <typename T, int D, int N, int LAYOUT, int CPT, int EPI>
__global__ void cg_hop_kernel(const CG_GRID_CONSTANT CgHopArgs a, int64_t per_sample) {
    const int64_t b = blockIdx.y;
    const int64_t tid = (int64_t)blockIdx.x * CG_THREADS + threadIdx.x;
    double part = 0;
    if (tid < per_sample) part = cg_hop_thread<T, D, N, LAYOUT, CPT, EPI>(a, b, tid);
    if (EPI != 0) cg_warp_partial(part, a.partials + b * a.nblk + blockIdx.x * CG_WARPS + (threadIdx.x >> 5));
}

template <typename T, int OP>
__global__ void cg_la_kernel(const CG_GRID_CONSTANT CgIterArgs a) {
    const int64_t b = blockIdx.y;
    const int64_t e = (int64_t)blockIdx.x * CG_THREADS + threadIdx.x;
    double part = 0;
    if (e < a.n) part = cg_la_element<T, OP>(a, b, e);
    if (OP <= 1) cg_warp_partial(part, a.partials + b * a.nblk + blockIdx.x * CG_WARPS + (threadIdx.x >> 5));
}

__global__ void cg_reduce_kernel(const double* partials, double* sums, int64_t stride, int64_t count) {
    const int64_t b = blockIdx.x;
    double s = 0;
    for (int64_t j = threadIdx.x; j < count; j += CG_THREADS) s += partials[b * stride + j];
    cg_block_sum(s, sums + b);
}

template <typename T, int D, int N, int LAYOUT, int CPT, int EPI>
static int cg_hop_launch(const CgHopArgs& a, void* stream) {
    const int64_t per_sample = a.half_volume * (N / CPT);
    if (a.batch == 0 || per_sample == 0) return 0;
    const dim3 grid((unsigned)((per_sample + CG_THREADS - 1) / CG_THREADS), (unsigned)a.batch);
    cg_hop_kernel<T, D, N, LAYOUT, CPT, EPI><<<grid, CG_THREADS, 0, (cudaStream_t)stream>>>(a, per_sample);
    return (int)cudaGetLastError();
}

template <typename T, int OP>
static int cg_la_launch(const CgIterArgs& a, void* stream) {
    if (a.batch == 0 || a.n == 0) return 0;
    const dim3 grid((unsigned)((a.n + CG_THREADS - 1) / CG_THREADS), (unsigned)a.batch);
    cg_la_kernel<T, OP><<<grid, CG_THREADS, 0, (cudaStream_t)stream>>>(a);
    return (int)cudaGetLastError();
}

static int cg_reduce_launch(const double* partials, double* sums, int64_t stride, int64_t count, int64_t batch,
                            void* stream) {
    if (batch == 0) return 0;
    cg_reduce_kernel<<<(unsigned)batch, CG_THREADS, 0, (cudaStream_t)stream>>>(partials, sums, stride, count);
    return (int)cudaGetLastError();
}
#else
template <typename T, int D, int N, int LAYOUT, int CPT, int EPI>
static int cg_hop_launch(const CgHopArgs& a, void* stream) {
    (void)stream;
    const int64_t per_sample = a.half_volume * (N / CPT);
    const int64_t nwarp = (per_sample + CG_THREADS - 1) / CG_THREADS * CG_WARPS;
    for (int64_t b = 0; b < a.batch; ++b)
        for (int64_t w = 0; w < nwarp; ++w) {
            double s = 0;
            for (int64_t t = w * 32; t < (w + 1) * 32 && t < per_sample; ++t)
                s += cg_hop_thread<T, D, N, LAYOUT, CPT, EPI>(a, b, t);
            if (EPI != 0) a.partials[b * a.nblk + w] = s;
        }
    return 0;
}

template <typename T, int OP>
static int cg_la_launch(const CgIterArgs& a, void* stream) {
    (void)stream;
    const int64_t nwarp = (a.n + CG_THREADS - 1) / CG_THREADS * CG_WARPS;
    for (int64_t b = 0; b < a.batch; ++b)
        for (int64_t w = 0; w < nwarp; ++w) {
            double s = 0;
            for (int64_t e = w * 32; e < (w + 1) * 32 && e < a.n; ++e) s += cg_la_element<T, OP>(a, b, e);
            if (OP <= 1) a.partials[b * a.nblk + w] = s;
        }
    return 0;
}

static int cg_reduce_launch(const double* partials, double* sums, int64_t stride, int64_t count, int64_t batch,
                            void* stream) {
    (void)stream;
    for (int64_t b = 0; b < batch; ++b) {
        double s = 0;
        for (int64_t j = 0; j < count; ++j) s += partials[b * stride + j];
        sums[b] = s;
    }
    return 0;
}
#endif

// ---- one iteration ------------------------------------------------------------------------------------
//   [s0]->[s1]->[s2]   hop, hop (+|y|^2), reduce, hop, hop (r update, +|r|^2), reduce, x and p
template <typename T, int D, int N, int LAYOUT, int CPT>
static int cg_iteration_t(const CgIterArgs& a, void* stream) {
    CgHopArgs h;
    memset(&h, 0, sizeof(h));
    h.tiny = a.tiny;
    h.batch = a.batch;
    h.half_volume = a.half_volume;
    h.link_batch_stride = a.link_batch_stride;
    h.scale_batch_stride = a.scale_batch_stride;
    h.nblk = a.nblk;
    h.D = a.D; h.N = a.N; h.dtype = a.dtype; h.layout = a.layout; h.cpt = a.cpt; h.device = a.device;
    h.partials = a.partials;
    // partial sums (one per warp) per sample of a hop and of a linear-algebra pass
    const int64_t count = (a.half_volume * (N / CPT) + CG_THREADS - 1) / CG_THREADS * CG_WARPS;
    const int64_t count_la = (a.n + CG_THREADS - 1) / CG_THREADS * CG_WARPS;
    int err;
    // w = H_oe p
    h.out = a.w; h.psi = a.p; h.links = a.links1; h.sign = a.sign1; h.nbr = a.nbr1; h.spin = a.spin[0];
    if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 0>(h, stream))) return err;
    // y = p - kappa^2 H_eo w  (fused: and |y|^2 = <p, A p>)
    h.out = a.y; h.psi = a.w; h.links = a.links0; h.sign = a.sign0; h.nbr = a.nbr0; h.add = a.p; h.scale = a.scale;
    if (a.la) {
        if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 1>(h, stream))) return err;
        if ((err = cg_reduce_launch(a.partials, a.sums, a.nblk, count, a.batch, stream))) return err;
    } else if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 0>(h, stream))) return err;
    // w = H^dag_oe y
    h.out = a.w; h.psi = a.y; h.links = a.links1; h.sign = a.sign1; h.nbr = a.nbr1; h.add = 0; h.scale = 0;
    h.spin = a.spin[1];
    if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 0>(h, stream))) return err;
    // A p = y - kappa^2 H^dag_eo w
    h.psi = a.w; h.links = a.links0; h.sign = a.sign0; h.nbr = a.nbr0; h.add = a.y; h.scale = a.scale;
    if (a.la) {  // r -= alpha A p and |r|^2 in the hop; then x and p
        h.out = 0; h.r = a.r; h.rr = a.rr; h.pAp = a.sums;
        if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 2>(h, stream))) return err;
        if ((err = cg_reduce_launch(a.partials, a.sums + a.batch, a.nblk, count, a.batch, stream))) return err;
        return cg_la_launch<T, 3>(a, stream);
    }
    h.out = a.Ap;
    if ((err = cg_hop_launch<T, D, N, LAYOUT, CPT, 0>(h, stream))) return err;
    if ((err = cg_la_launch<T, 0>(a, stream))) return err;
    if ((err = cg_reduce_launch(a.partials, a.sums, a.nblk, count_la, a.batch, stream))) return err;
    if ((err = cg_la_launch<T, 1>(a, stream))) return err;
    if ((err = cg_reduce_launch(a.partials, a.sums + a.batch, a.nblk, count_la, a.batch, stream))) return err;
    return cg_la_launch<T, 2>(a, stream);
}

#define CG_CASES(MACRO) \
    MACRO(4, 3, 1, 1) MACRO(4, 3, 1, 3) MACRO(4, 3, 2, 1) MACRO(4, 3, 2, 3) \
    MACRO(2, 3, 1, 1) MACRO(2, 3, 1, 3) MACRO(2, 3, 2, 1) MACRO(2, 3, 2, 3) \
    MACRO(4, 2, 1, 1) MACRO(4, 2, 1, 2) MACRO(2, 2, 1, 1) MACRO(2, 2, 1, 2)

template <typename T>
static int cg_iteration_dispatch(const CgIterArgs& a, void* stream) {
#define CG_ITER_CASE(DD, NN, LL, CC) \
    if (a.D == DD && a.N == NN && a.layout == LL && a.cpt == CC) return cg_iteration_t<T, DD, NN, LL, CC>(a, stream);
    CG_CASES(CG_ITER_CASE)
#undef CG_ITER_CASE
    return -1;
}

template <typename T>
static int cg_hop_dispatch(const CgHopArgs& a, void* stream) {
    if (a.epilogue != 0) return -1;  // the single hop entry point: plain hops only
#define CG_HOP_CASE(DD, NN, LL, CC) \
    if (a.D == DD && a.N == NN && a.layout == LL && a.cpt == CC) return cg_hop_launch<T, DD, NN, LL, CC, 0>(a, stream);
    CG_CASES(CG_HOP_CASE)
#undef CG_HOP_CASE
    return -1;
}

#ifdef __CUDACC__
#define CG_DEVICE_GUARD_BEGIN(dev) \
    int current = -1; int gerr = (int)cudaGetDevice(&current); if (gerr) return gerr; \
    const int switched = (current != (dev)); \
    if (switched && (gerr = (int)cudaSetDevice(dev))) return gerr;
#define CG_DEVICE_GUARD_END(code) \
    if (switched) { gerr = (int)cudaSetDevice(current); if ((code) == 0 && gerr) (code) = gerr; }
#else
#define CG_DEVICE_GUARD_BEGIN(dev) (void)(dev);
#define CG_DEVICE_GUARD_END(code) (void)(code);
#endif

extern "C" {
int cg_is_cuda(void) {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

int cg_iter_args_size(void) { return (int)sizeof(CgIterArgs); }
int cg_hop_args_size(void) { return (int)sizeof(CgHopArgs); }

// Every entry point returns 0 on success, -1 for an unsupported combination, a cudaError_t otherwise.
int cg_iteration(const CgIterArgs* a, void* stream) {
    CG_DEVICE_GUARD_BEGIN(a->device)
    int code = -1;
    if (a->dtype == 0) code = cg_iteration_dispatch<double>(*a, stream);
    else if (a->dtype == 1) code = cg_iteration_dispatch<float>(*a, stream);
    CG_DEVICE_GUARD_END(code)
    return code;
}

int cg_hop(const CgHopArgs* a, void* stream) {
    CG_DEVICE_GUARD_BEGIN(a->device)
    int code = -1;
    if (a->dtype == 0) code = cg_hop_dispatch<double>(*a, stream);
    else if (a->dtype == 1) code = cg_hop_dispatch<float>(*a, stream);
    CG_DEVICE_GUARD_END(code)
    return code;
}

const char* cg_error_string(int code) {
    if (code == -1) return "unsupported (dtype, D, N, layout, colours per thread)";
#ifdef __CUDACC__
    return cudaGetErrorString((cudaError_t)code);
#else
    return code == 0 ? "no error" : "unknown error";
#endif
}
}
"""


# ---- ctypes mirrors -------------------------------------------------------------------------------------
class _Spin(ctypes.Structure):
    _fields_ = [
        ("proj_perm", (ctypes.c_int32 * 2) * 8),
        ("proj_coef", ((ctypes.c_double * 2) * 2) * 8),
        ("rec_perm", (ctypes.c_int32 * 2) * 8),
        ("rec_coef", ((ctypes.c_double * 2) * 2) * 8),
    ]


class _HopArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in
                ("out", "psi", "links", "sign", "nbr", "add", "scale", "r", "rr", "pAp", "partials")] + [
        ("tiny", ctypes.c_double)] + [(name, ctypes.c_int64) for name in
                                       ("batch", "half_volume", "link_batch_stride", "scale_batch_stride", "nblk")] + [
        (name, ctypes.c_int32) for name in ("D", "N", "dtype", "layout", "cpt", "epilogue", "device", "reserved")] + [
        ("spin", _Spin)]


class _IterArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in
                ("x", "r", "p", "w", "y", "Ap", "links0", "links1", "sign0", "sign1", "nbr0", "nbr1", "scale", "rr",
                 "target", "conv_in", "conv_out", "rr_out", "iterations", "partials", "sums")] + [
        ("tiny", ctypes.c_double)] + [(name, ctypes.c_int64) for name in
                                       ("batch", "half_volume", "n", "link_batch_stride", "scale_batch_stride", "nblk")] + [
        (name, ctypes.c_int32) for name in ("D", "N", "dtype", "layout", "cpt", "la", "device", "reserved")] + [
        ("spin", _Spin * 2)]


class _CGBackend(_fused._Backend):
    """The loaded CG library (`fused.load_backend(..., backend_class=_CGBackend)`): `call(name, args,
    stream)` raises RuntimeError on a nonzero return code."""

    SOURCE = CG_KERNEL_SOURCE
    NAME = "neoqcd_cg"

    def __init__(self, target, path):
        self.target = target
        self.path = str(path)
        self.rebuilt_from = None
        lib = ctypes.CDLL(self.path)
        lib.cg_is_cuda.restype = ctypes.c_int
        lib.cg_error_string.argtypes = [ctypes.c_int]
        lib.cg_error_string.restype = ctypes.c_char_p
        for name, struct, size_name in (("cg_iteration", _IterArgs, "cg_iter_args_size"),
                                        ("cg_hop", _HopArgs, "cg_hop_args_size")):
            size = getattr(lib, size_name)
            size.restype = ctypes.c_int
            if size() != ctypes.sizeof(struct):
                raise _fused.BackendUnavailable(f"argument layout mismatch ({name}): library {size()} bytes, "
                                                f"ctypes {ctypes.sizeof(struct)}")
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.POINTER(struct), ctypes.c_void_p]
            fn.restype = ctypes.c_int
        if bool(lib.cg_is_cuda()) != (target == "cuda"):
            raise _fused.BackendUnavailable(f"library {self.path} is not a {target} build")
        self._lib = lib
        self._fns = {"cg_iteration": lib.cg_iteration, "cg_hop": lib.cg_hop}

    def call(self, name, args, stream):
        code = self._fns[name](ctypes.byref(args), stream)
        if code != 0:
            raise RuntimeError(f"neoqcd fused CG kernel {name} ({self.target}) failed: code {code}: "
                               f"{self._lib.cg_error_string(code).decode(errors='replace')}")


def load_cg_backend(target, device=None, backend_class=None):
    """The CG library for target "cuda" or "cpu" (built at first use, cached; BackendUnavailable with
    the reason). `backend_class`: a `_CGBackend` subclass with another SOURCE and NAME (tests)."""
    return _fused.load_backend(target, device, backend_class or _CGBackend)


def cg_backend_status(target, device=None):
    return _fused.backend_status(target, device, _CGBackend)


# ---- helpers ----------------------------------------------------------------------------------------
def _target_of(device):
    return "cuda" if torch.device(device).type == "cuda" else "cpu"


def _device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _launch(backend, name, args, device):
    """Run on the tensors' device, torch's current stream, made current through torch if it is not."""
    if device.type != "cuda":
        backend.call(name, args, None)
    elif torch.cuda.current_device() == device.index:
        backend.call(name, args, torch.cuda.current_stream(device).cuda_stream)
    else:
        with torch.cuda.device(device):
            backend.call(name, args, torch.cuda.current_stream(device).cuda_stream)


def _plain(t):
    return t.is_contiguous() and not t.is_conj() and not t.is_neg() and t.data_ptr() % t.element_size() == 0


def _set_spin(spin, op, dagger):
    """The spin tables of op's hop (dagger: both coefficients negated), as fused.py builds them."""
    sp = op._spin
    D, H = op.geometry.D, sp["H"]
    K = 2 * D
    sign = -1.0 if dagger else 1.0
    pc = sp["proj_coef"].reshape(K, H) * sign
    rc = sp["rec_coef"].reshape(K, H) * sign
    pp = sp["proj_perm"].reshape(K, H)
    for k in range(K):
        for j in range(H):
            spin.proj_perm[k][j] = int(pp[k, j])
            spin.proj_coef[k][j][0] = float(pc[k, j].real)
            spin.proj_coef[k][j][1] = float(pc[k, j].imag)
            spin.rec_perm[k][j] = int(op._rec_local[k, j])
            spin.rec_coef[k][j][0] = float(rc[k, j].real)
            spin.rec_coef[k][j][1] = float(rc[k, j].imag)


def compress_links(full, D, tol):
    """12-real form of gathered links `full` (BL, V/2, 2D, 3, 3) (`HalfLatticeWilson._links[t]`):
    (rows 0 and 1 as (BL, 2D, 2, 3, V/2), det of the time terms k = 0, D as (BL, 2, V/2) int8, the
    largest deviation of the rebuilt third row), or (None, None, deviation) if the rebuilt third row
    det(M) conj(row 0 x row 1) is off by more than `tol`, a determinant is not +-1 within `tol`, or a
    term other than the two time terms has determinant -1 (module docstring)."""
    m0, m1, m2 = full[..., 0, :], full[..., 1, :], full[..., 2, :]
    cross = torch.stack([m0[..., 1] * m1[..., 2] - m0[..., 2] * m1[..., 1],
                         m0[..., 2] * m1[..., 0] - m0[..., 0] * m1[..., 2],
                         m0[..., 0] * m1[..., 1] - m0[..., 1] * m1[..., 0]], dim=-1)
    det = (m2 * cross).sum(-1)  # det M = row 2 . (row 0 x row 1), (BL, V/2, 2D)
    sign = torch.where(det.real >= 0, torch.ones_like(det.real), -torch.ones_like(det.real))
    dev_row = (sign.unsqueeze(-1) * cross.conj() - m2).abs().amax()
    dev_det = (det - sign).abs().amax()
    others = [k for k in range(2 * D) if k not in (0, D)]
    bad_other = (sign[..., others] < 0).any()
    dev, bad = torch.stack((torch.maximum(dev_row, dev_det), bad_other.to(dev_row.dtype))).tolist()
    if not dev <= tol or bad:  # NaN-safe
        return None, None, dev
    rows = full[..., :2, :].permute(0, 2, 3, 4, 1).contiguous()
    det_time = sign[..., [0, D]].permute(0, 2, 1).to(torch.int8).contiguous()
    return rows, det_time, dev


def _links12(op):
    """The 12-real links of both target parities of `op` (cached on the operator, rebuilt when its
    links tensor changes, e.g. after `to(dtype)`), or None when they fail the check of `compress_links`."""
    cache = op.__dict__.get("_cg12_cache")
    if cache is not None and cache["ref"] is op._links[0]:
        return cache["data"]
    data = None
    if op.geometry.N == 3:
        tol = _TOL12[op.dtype]
        parts, devs = [], []
        for t in (0, 1):
            rows, det, dev = compress_links(op._links[t], op.geometry.D, tol)
            devs.append(dev)
            parts.append((rows, det))
        if all(rows is not None for rows, _ in parts):
            data = parts
        op.__dict__["_cg12_deviation"] = max(devs)
    op.__dict__["_cg12_cache"] = {"ref": op._links[0], "data": data}
    return data


def uses_12_real_links(op):
    """True when `op`'s links pass the check of the 12-real form (SU(3) to the dtype's tolerance)."""
    return _links12(op) is not None


def _fused_operator(apply_normal):
    """The FusedHalfLatticeWilson whose unmodified `normal` is `apply_normal` with a compiled kernel and
    the "soa" layout, else None."""
    op = getattr(apply_normal, "__self__", None)
    if not isinstance(op, FusedHalfLatticeWilson) or not op.compiled or op.link_layout != "soa":
        return None
    cls = type(op)
    if (getattr(apply_normal, "__func__", None) is not HalfLatticeWilson.normal or cls.normal is not HalfLatticeWilson.normal
            or cls.apply is not FusedHalfLatticeWilson.apply or cls.hop is not FusedHalfLatticeWilson.hop
            or cls._hop_kernel is not FusedHalfLatticeWilson._hop_kernel):
        return None
    if op.geometry.D not in (2, 4) or op.geometry.N not in (2, 3):
        return None
    return op


# ---- the step -----------------------------------------------------------------------------------------
class FusedCGIteration:
    """`lean_cg` step: one CG iteration of `op.normal` in one library call (module docstring).

    Args: `la` "fused" or "split", `links` "full" or "12", `cpt` colours per hop thread (1, or 0 for
    N), `device` (its type selects the library: "cuda" or the "cpu" emulation), `fallback` (a step
    for iterations this one does not take, e.g. `fused_hmc.FusedCGStep`; None: the torch body).
    Attributes: `calls` (iterations it ran or handed to the fallback and that ran there), `own_calls`
    (iterations it ran itself), `full_link_operators` (operators whose links failed the 12-real
    check and ran with full links).
    """

    def __init__(self, la="fused", links="full", cpt=1, device="cuda", fallback=None, backend=None):
        if la not in ("fused", "split"):
            raise ValueError(f"la must be 'fused' or 'split', got {la!r}")
        if links not in _LAYOUT:
            raise ValueError(f"links must be one of {tuple(_LAYOUT)}, got {links!r}")
        self.la, self.links, self.cpt = la, links, int(cpt)
        self.device = _device(device)
        self.target = _target_of(self.device)
        self.fallback = fallback
        self.backend = backend if backend is not None else load_cg_backend(self.target, self.device)
        self.calls = 0
        self.own_calls = 0
        self.full_link_operators = 0
        self._op_state = None   # (links ref, field shape, device, args, keep-alive, kappa ref)
        self._scratch = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["backend"] = None  # ctypes handles: re-acquired at the first call
        state["_op_state"] = None
        state["_scratch"] = {}
        return state

    def _get_backend(self):
        if self.backend is None:
            self.backend = load_cg_backend(self.target, self.device)
        return self.backend

    def _decline(self, *args):
        if self.fallback is None:
            return None
        out = self.fallback(*args)
        if out is not None:
            self.calls += 1
        return out

    def uses_12_real_links(self, op):
        return self.links == "12" and uses_12_real_links(op)

    def _scratch_for(self, x, nblk):
        key = (tuple(x.shape), x.dtype, str(x.device), nblk, self.la)
        s = self._scratch.get(key)
        if s is None:
            self._scratch.clear()  # one shape at a time (a solve uses one)
            B = x.shape[0]
            s = {"w": torch.empty_like(x), "y": torch.empty_like(x),
                 "Ap": torch.empty_like(x) if self.la == "split" else None,
                 "partials": torch.empty((B, nblk), dtype=torch.float64, device=x.device),
                 "sums": torch.empty((2, B), dtype=torch.float64, device=x.device)}
            self._scratch[key] = s
        return s

    def _operator_args(self, op, x):
        """The argument structure for `op` and the field batch of x (links, tables, scratch), cached
        while the operator's links and kappa tensors and the field shape stay the same."""
        st = self._op_state
        if (st is not None and st[0] is op._links[0] and st[1] == tuple(x.shape) and st[2] == x.device
                and st[5] is op._scale_neg_k2):
            return st[3]
        geo = op.geometry
        D, N = geo.D, geo.N
        B, V2 = x.shape[0], x.shape[1]
        n = x[0].numel()
        cpt = N if self.cpt == 0 else self.cpt
        layout = _LAYOUT[self.links]
        keep = []
        if layout == 2:
            data = _links12(op)
            if data is None:
                self.full_link_operators += 1
                warnings.warn(f"neoqcd fused CG ({self.links} links): the links fail the 12-real check (largest "
                              f"deviation {op.__dict__.get('_cg12_deviation')}); this operator runs with full links",
                              RuntimeWarning, stacklevel=3)
                layout = 1
        if layout == 2:
            links = [data[0][0], data[1][0]]
            signs = [data[0][1], data[1][1]]
        else:
            links = [_fused._raw(op._kernel_links(0)), _fused._raw(op._kernel_links(1))]
            signs = [None, None]
        BL = links[0].shape[0]
        if BL not in (1, B):
            raise ValueError(f"field batch {B} does not match the link batch {BL}")
        scale = _fused._raw(op._scale_neg_k2)
        if scale.shape[0] not in (1, B):
            raise ValueError(f"kappa of shape {tuple(scale.shape)} for batch {B}")
        nblk = max(-(-(V2 * (N // cpt)) // _THREADS), -(-n // _THREADS)) * (_THREADS // 32)  # partials: one per warp
        scratch = self._scratch_for(x, nblk)
        a = _IterArgs()
        a.w, a.y = scratch["w"].data_ptr(), scratch["y"].data_ptr()
        a.Ap = scratch["Ap"].data_ptr() if scratch["Ap"] is not None else None
        a.links0, a.links1 = links[0].data_ptr(), links[1].data_ptr()
        a.sign0 = signs[0].data_ptr() if signs[0] is not None else None
        a.sign1 = signs[1].data_ptr() if signs[1] is not None else None
        a.nbr0, a.nbr1 = op._nbr32[0].data_ptr(), op._nbr32[1].data_ptr()
        a.scale = scale.data_ptr()
        a.partials, a.sums = scratch["partials"].data_ptr(), scratch["sums"].data_ptr()
        code, real = _DTYPES[x.dtype]
        a.tiny = float(torch.finfo(real).tiny)
        a.batch, a.half_volume, a.n = B, V2, n
        a.link_batch_stride = 0 if BL == 1 else links[0].stride(0)
        a.scale_batch_stride = 0 if scale.shape[0] == 1 else 1
        a.nblk = nblk
        a.D, a.N, a.dtype, a.layout, a.cpt = D, N, code, layout, cpt
        a.la = 1 if self.la == "fused" else 0
        a.device = x.device.index if x.device.type == "cuda" else 0
        _set_spin(a.spin[0], op, False)
        _set_spin(a.spin[1], op, True)
        keep += links + [s for s in signs if s is not None] + [scale, op._nbr32[0], op._nbr32[1], scratch]
        self._op_state = (op._links[0], tuple(x.shape), x.device, a, keep, op._scale_neg_k2)
        return a

    def __call__(self, apply_normal, x, r, p, rr, target, converged, iterations):
        op = _fused_operator(apply_normal)
        args = (apply_normal, x, r, p, rr, target, converged, iterations)
        if op is None or op.kernel != self.target or x.dtype not in _DTYPES or x.dtype != op.dtype:
            return self._decline(*args)
        code, real = _DTYPES[x.dtype]
        dev = x.device
        if not (dev.type == self.device.type and all(_plain(t) and t.dtype == x.dtype and t.shape == x.shape for t in (x, r, p))
                and tuple(x.shape[1:]) == tuple(op.field_shape[1:]) and op.device == dev
                and rr.dtype == real and iterations.dtype == torch.int64 and _plain(iterations)
                and converged.dtype == torch.bool
                and all(t.device == dev for t in (r, p, rr, target, converged, iterations))):
            return self._decline(*args)
        if torch.is_grad_enabled():
            needs = [name for name, v in (("x", x), ("r", r), ("p", p), ("rr", rr), ("target", target), ("links", op.U))
                     if torch.is_tensor(v) and v.requires_grad]
            if needs:
                raise RuntimeError(f"FusedCGIteration is not differentiable, but {', '.join(needs)} require(s) grad "
                                   "with grad mode on: use the torch path or call it under torch.no_grad()")
        a = self._operator_args(op, x)
        rr_c = _fused._raw(rr)
        target_c = _fused._raw(target.to(dtype=real))
        conv_in = _fused._raw(converged)
        B = x.shape[0]
        rr_out = torch.empty(B, dtype=real, device=dev)
        conv_out = torch.empty(B, dtype=torch.bool, device=dev)
        a.x, a.r, a.p = x.data_ptr(), r.data_ptr(), p.data_ptr()
        a.rr, a.target = rr_c.data_ptr(), target_c.data_ptr()
        a.conv_in, a.conv_out = conv_in.data_ptr(), conv_out.data_ptr()
        a.rr_out, a.iterations = rr_out.data_ptr(), iterations.data_ptr()
        _launch(self._get_backend(), "cg_iteration", a, dev)
        self.calls += 1
        self.own_calls += 1
        return rr_out, conv_out


def make_cg_step(name, device, fallback=None, backend=None):
    """The step of CG kernel `name` (CG_KERNELS but "step") on `device`, with `fallback`."""
    if name not in _VARIANTS:
        raise ValueError(f"cg kernel must be one of {CG_KERNELS[1:]} here, got {name!r}")
    la, links, cpt = _VARIANTS[name]
    return FusedCGIteration(la=la, links=links, cpt=cpt, device=device, fallback=fallback, backend=backend)


# ---- a single hop through the CG library (tests, benchmarks) ------------------------------------------
def hop(op, psi, t, dagger=False, scale=None, add=None, links="full", cpt=1, backend=None):
    """scale * H psi + add (H^dagger with dagger) to target parity t, through the CG library's hop with
    `links` "full" (the operator's soa links) or "12" (refused: ValueError if the links fail the check)
    and `cpt` colours per thread (0: N). `op` is a compiled FusedHalfLatticeWilson; psi a plain field."""
    backend = backend or load_cg_backend(_target_of(psi.device), psi.device)
    geo = op.geometry
    psi = _fused._aligned(psi)
    if psi.dtype != op.dtype or tuple(psi.shape[1:]) != tuple(op.field_shape[1:]) or psi.device != op.device:
        raise ValueError("field does not match the operator (dtype, shape or device)")
    code, real = _DTYPES[psi.dtype]
    a = _HopArgs()
    if links == "12":
        data = _links12(op)
        if data is None:
            raise ValueError("the links fail the 12-real check")
        L, sgn = data[t]
        a.layout = 2
        a.sign = sgn.data_ptr()
    else:
        L, sgn = _fused._raw(op._kernel_links(t)), None
        a.layout = 1
    B = psi.shape[0]
    out = torch.empty_like(psi)
    a.out, a.psi, a.links, a.nbr = out.data_ptr(), psi.data_ptr(), L.data_ptr(), op._nbr32[t].data_ptr()
    keep = [L, sgn]
    if scale is not None:
        scale = _fused._raw(scale.to(device=psi.device, dtype=real))
        a.scale = scale.data_ptr()
        a.scale_batch_stride = 0 if scale.shape[0] == 1 else 1
        keep.append(scale)
    if add is not None:
        add = _fused._aligned(add)
        a.add = add.data_ptr()
        keep.append(add)
    a.batch, a.half_volume = B, psi.shape[1]
    a.link_batch_stride = 0 if L.shape[0] == 1 else L.stride(0)
    a.D, a.N, a.dtype = geo.D, geo.N, code
    a.cpt = geo.N if cpt == 0 else int(cpt)
    a.device = psi.device.index if psi.device.type == "cuda" else 0
    _set_spin(a.spin, op, dagger)
    _launch(backend, "cg_hop", a, _device(psi.device))
    return out


def bench_hop_variant(name, op, x):
    """(hop, normal, link reals) callables of a hop variant of the benchmark: "soa_c3" (full links, one
    thread per site), "soa12" (12-real links), "soa12_c3"; the normal operator as four such hops."""
    links = "12" if name.startswith("soa12") else "full"
    cpt = 0 if name.endswith("_c3") else 1
    if links == "12" and not uses_12_real_links(op):
        raise ValueError("the links fail the 12-real check")
    backend = load_cg_backend(_target_of(x.device), x.device)
    neg = op._scale_neg_k2

    def h(v, t, dagger=False, scale=None, add=None):
        return hop(op, v, t, dagger, scale, add, links=links, cpt=cpt, backend=backend)

    def normal():
        y = h(h(x, 1), 0, scale=neg, add=x)
        return h(h(y, 1, True), 0, True, scale=neg, add=y)

    return (lambda: h(x, 1)), normal, (12 if links == "12" else None)
