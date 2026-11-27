"""Fused kernels of the residual flow's per-link map (smearing.ResidualNormalizingFlows._update_mask) and of its inverse.

The residual layer updates the links of a mask by U' = exp(iQ) U, with Q from Om = C U^dagger as in the stout step, but
its staple sum depends on the updated link itself through the loop features:

    z_k = Re Tr(S_k U)/3, z_{k+6} = Im Tr(S_k U)/3          (k = 0..5, the oriented staples of the link)
    w_f = lin_f + sum_g quad_fg z_g                            (lin, quad: the coefficients of the staple's class)
    alpha_k = delta (w_k - i w_{k+6}) / 3,  C = sum_k alpha_k S_k^dagger

(only the real parts, alpha_k = delta w_k / 3, without residual_include_imag). The staples never contain a link of the
mask, so the map is local, as the stout kernel of fused_smearing.py, whose device functions (Q, the coefficients of
exp(iQ), X, the polynomial part of the Jacobian) this source includes.

Jacobian. As in fused_smearing.py, log|det J| = log|det(1 + B)| on the tangent space, column b of B the coordinates of
-i X^dagger dX for dU = i e_b U. The only change is dQ: besides the term of the stout step (C fixed),
dQ_b = L(e_b) = -(M + M^dagger)/2 + Re Tr(M)/3 with M = e_b Om^dagger, the staple sum moves with U:

    dC_b U^dagger = sum_k dalpha_k(b) (U S_k)^dagger,  dalpha_k(b) = delta (dw_k(b) - i dw_{k+6}(b)) / 3,
    dw_f(b) = sum_g quad_fg dz_g(b),  dz_g(b) from d Tr(S_k U)/3 = (i/3) Tr(e_b U S_k),

and its contribution to dQ is the map Om -> Q applied to it, Qmap(N) = i/2 (N^dagger - N) - i/6 Tr(N^dagger - N).
Qmap is real linear, so for every staple the two hermitian traceless matrices Qmap(V^dagger) and Qmap(i V^dagger),
V = U S_k, give the contribution of all eight columns: column b takes dz(b) (the derivatives of the features), turns
it into dw(b) with the quadratic form and sums dalpha_k(b) over the coordinates of those two matrices. The rest of the
column (P = Q dQ, dc1, dc0, X^dagger (f1 dQ + f2 (P + P^dagger)), the polynomial vectors v1, v0) and the left-looking
LU of 1 + B are those of the stout step. Without the quadratic term (quad = None) dz is not needed and the Jacobian is
the stout one.

log|det J| is clamped below at log(1e-12), as the torch path (torch.log(torch.clamp(det.abs(), min=1e-12))).

Inverse. U_0 = U', U_{k+1} = X(U_k)^dagger U' with X(U) recomputed from U (features, C, Q, exp), stopping at the first
k with max_ij |(X(U_k) U_k - U')_ij| <= tol, or at max_iter: sun.invert_left_update with check_every = 1, link by link
(the torch path checks every 4 iterations on the whole batch, so it may iterate up to 3 times more: both stop within
tol of the fixed point). Then the residual and the iterations per link, and minus log|det J| of the step at U.

Same mathematics as the torch path, in the same order where it is cheap to keep it: features from S_k U (torch's
loops = SUN_mul(staples, U)), the staple sum accumulated over k = 0..5. Agreement with the torch path: see
test/test_fused_residual.py (CPU emulation).

Kernels: res_coop_kernel<T, NF, QUAD, INVERSE> (the step: U', log|det J|; or its inverse), NF = 6 or 12 features,
QUAD whether the quadratic term is present. A mask of the NEO-REX layer moves a few tens of links per configuration
(18-24 at 16^4, L_d = 3), so a call is a few thousand links and its time is the latency of one link: eight threads
(lanes of one warp) share a link, lane k < 6 its staple k (features, their derivatives, alpha_k S_k^dagger), lane b
column b of the Jacobian, lane 0 the map and the LU, through shared memory (ResShared) between __syncwarp's; 8 links
per block of 64 threads. The CPU emulation runs the same phases lane after lane. The staples with the convolution of
n_pt = 1 take two kernels for the same reason: res_parts_kernel, one term eta[nu] (upper_nu + lower_nu) of the
convolution of one staple link per thread (54 per staple), then res_staples_conv_kernel, one staple per thread.
Layouts (contiguous): links (batch, n, 3, 3) complex128, staples (batch, 6, n, 3, 3) as
ResidualNormalizingFlows._selected_staples returns them, lin (batch, ncls, NF) and quad (batch, ncls, NF, NF) float64
per class (one class in shared mode), the class of each staple slot (n, 6) int32 (-1: no coefficient), delta (batch,)
float64.

The kernels have no backward: they run where no gradient is recorded (the NEO-REX evaluation). Build, cache and CPU
emulation: those of fused.py (fused._build, fused.load_backend with this module's _Backend).
"""

import ctypes

import torch

import neoqcd.fused as fused
import neoqcd.fused_smearing as fs

_RES_SOURCE = r"""
// ===================================================================================================
// neoqcd: the residual flow's per-link map (smearing.ResidualNormalizingFlows._update_mask) and its inverse,
// on top of the stout device functions above; conventions: src/neoqcd/fused_residual.py.
// ===================================================================================================

struct ResLinksArgs {
    const void* U;          // (batch, n, 3, 3) complex: links U (step) or U' (inverse)
    const void* staples;    // (batch, 6, n, 3, 3) complex: oriented staples
    const void* lin;        // (batch, ncls, nfeat) real
    const void* quad;       // (batch, ncls, nfeat, nfeat) real, or null (no quadratic term)
    const void* delta;      // (batch,) real
    const void* cls;        // (n, 6) int32: class of each staple slot, -1 for none
    void* out;              // (batch, n, 3, 3) complex: U' (step) or U (inverse)
    void* logdet;           // (batch, n) real: log|det J| (step), -log|det J| at U (inverse)
    void* residual;         // (batch, n) real: max |X(U) U - U'| (inverse)
    void* iterations;       // (batch, n) int32: fixed-point iterations (inverse)
    int64_t batch, n;
    double tol;
    int32_t ncls, nfeat, max_iter, jacobian;
    int32_t dtype, device;
};

// staple k of link s of chain b
template <typename T>
SNF_HD const SnfC<T>* res_staple(const ResLinksArgs& a, int64_t b, int64_t s, int k) {
    return static_cast<const SnfC<T>*>(a.staples) + ((b * 6 + k) * a.n + s) * 9;
}

// the class table row of feature f (staple f % 6) of link (b, s): lin and the row of quad, from class c (-1: none)
template <typename T>
SNF_HD int64_t res_row(const ResLinksArgs& a, int64_t b, int c, int f) {
    return ((int64_t)b * a.ncls + c) * a.nfeat + f;
}

// Qmap(N) = i/2 (N^dagger - N) - i/6 Tr(N^dagger - N): the change of Q for a change N of Om (snf_q, linear)
template <typename T>
SNF_HD void res_qmap(const SnfC<T> N[9], SnfC<T> Q[9]) {
    typedef SnfC<T> C;
    C Z[9];
    SNF_UNROLL
    for (int i = 0; i < 3; ++i) {
        SNF_UNROLL
        for (int j = 0; j < 3; ++j) Z[3 * i + j] = c_sub(c_conj(N[3 * j + i]), N[3 * i + j]);
    }
    const C tr = c_add(c_add(Z[0], Z[4]), Z[8]);
    const C tr3 = c_make<T>(tr.re / (T)3, tr.im / (T)3);
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) {
        const C z = (e % 4 == 0) ? c_sub(Z[e], tr3) : Z[e];
        Q[e] = c_make<T>((T)-0.5 * z.im, (T)0.5 * z.re);
    }
}

// H = sum_a c_a e_a (the inverse of the coordinates snf_coord on hermitian traceless matrices)
template <typename T>
SNF_HD void res_from_coords(const T c[SNF_GEN], SnfC<T> H[9]) {
    H[0] = c_make<T>(c[2] + c[7], 0);
    H[4] = c_make<T>(-c[2] + c[7], 0);
    H[8] = c_make<T>((T)-2 * c[7], 0);
    H[1] = c_make<T>(c[0], -c[1]);
    H[3] = c_make<T>(c[0], c[1]);
    H[2] = c_make<T>(c[3], -c[4]);
    H[6] = c_make<T>(c[3], c[4]);
    H[5] = c_make<T>(c[5], -c[6]);
    H[7] = c_make<T>(c[5], c[6]);
}

// Tr(e_b V) = sum_r (e_b)_{r, src_r} V_{src_r, r}
template <typename T>
SNF_HD SnfC<T> res_trace_eb(int b, const SnfC<T> V[9]) {
    SnfC<T> t = c_make<T>(0, 0);
    SNF_UNROLL
    for (int r = 0; r < 3; ++r) {
        int src, kind;
        snf_gen_row(b, r, &src, &kind);
        t = c_add(t, c_unit(kind, V[3 * src + r]));
    }
    return t;
}

// alpha_k = delta (w_k - i w_{k+6}) / 3 (or delta w_k / 3)
template <typename T, int NF>
SNF_HD SnfC<T> res_alpha(T delta, const T* w, int k) {
    const T wi = NF == 12 ? w[k + 6] : (T)0;
    return c_make<T>((delta * w[k]) / (T)3, (delta * -wi) / (T)3);
}

// Column b of 1 + B with dQ = L(e_b) + the change from C (coordinates dq, or none)
template <typename T>
SNF_HD void res_column(int b, const SnfC<T> Om[9], const SnfC<T> Q[9], const SnfC<T> X[9], const SnfC<T> f[3],
                       const T v1[SNF_GEN], const T v0[SNF_GEN], const T* dq, T v[SNF_GEN]) {
    typedef SnfC<T> C;
    C dQ[9];
    snf_dq(b, Om, dQ);
    if (dq != nullptr) {
        C E[9];
        res_from_coords(dq, E);
        SNF_UNROLL
        for (int e = 0; e < 9; ++e) dQ[e] = c_add(dQ[e], E[e]);
    }
    C P[9], Pp[9], H[9], G[9];
    m_mul<T, false, false>(P, Q, dQ);
    const T dc1 = (P[0].re + P[4].re) + P[8].re;
    T dc0 = 0;
    SNF_UNROLL
    for (int i = 0; i < 3; ++i) {
        SNF_UNROLL
        for (int j = 0; j < 3; ++j) dc0 += Q[3 * i + j].re * P[3 * j + i].re - Q[3 * i + j].im * P[3 * j + i].im;
    }
    m_herm((T)1, (T)0, P, Pp);
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) H[e] = c_add(c_mul(f[1], dQ[e]), c_mul(f[2], Pp[e]));
    m_mul<T, true, false>(G, X, H);
    SNF_UNROLL
    for (int e = 0; e < SNF_GEN; ++e) {
        const T bab = (dc1 * v1[e] + dc0 * v0[e]) + snf_coord(e, G).im;
        v[e] = e == b ? (T)1 + bab : bab;
    }
}

// ---------------------------------------------------------------------------------------------------
// Cooperative layout: RES_LANES = 8 threads per link (consecutive lanes of one warp). A mask moves a few tens of
// links per configuration, so a call is a few thousand links and its time is the latency of one link's chain:
// the chain is spread over eight lanes. Lane k < 6 owns staple k (its features, their derivatives, its term of
// C); lane b owns column b of the Jacobian; lane 0 the map (Om, Q, exp(iQ), U') and the LU. The lanes of a link
// exchange through a ResShared in shared memory and synchronize with __syncwarp on their eight lanes; the CPU
// emulation runs the same phases lane after lane. Every number is computed as in a single-thread order: sums
// over the staples in k = 0..5, over the features in g = 0..NF-1.
// ---------------------------------------------------------------------------------------------------

#define RES_LANES 8
#define RES_COOP_THREADS 64  // 8 links per block

template <typename T>
struct ResShared {
    T z[12];                      // features
    T dz[SNF_GEN][12];            // their derivatives along e_b (row b)
    T qri[6][2 * SNF_GEN];        // coordinates of Qmap(V_k^dagger) and Qmap(i V_k^dagger), V_k = U S_k
    union {
        SnfC<T> cpart[6][9];      // alpha_k S_k^dagger (the map), then
        T col[SNF_GEN][SNF_GEN];  // the columns of 1 + B (the Jacobian)
    } u;
    SnfC<T> Om[9], Q[9], X[9], f[3];
    T v1[SNF_GEN], v0[SNF_GEN];
};

// What one lane keeps across the phases
template <typename T>
struct ResLane {
    SnfC<T> U[9];   // the link (step), the current iterate (inverse)
    SnfC<T> S[9];   // staple `lane` (lanes 0..5)
    T residual;
    int it;
    bool done;
};

// Lane k < 6: the feature(s) of staple k, z_k = Re Tr(S_k U)/3 (z_{k+6} = Im), and with DERIV their derivatives
// along the eight directions dU = i e_b U (column k, k + 6 of dz) and the coordinates of Qmap(V^dagger) and
// Qmap(i V^dagger), V = U S_k
template <typename T, int NF, bool DERIV>
SNF_HD void res_p_staple(const ResLinksArgs& a, int64_t b, int64_t s, int k, bool load, ResLane<T>& st,
                         ResShared<T>& sh) {
    typedef SnfC<T> C;
    if (k >= 6) return;
    if (load) m_load(st.S, res_staple<T>(a, b, s, k));
    {
        C L[9];
        m_mul<T, false, false>(L, st.S, st.U);
        const C tr = c_add(c_add(L[0], L[4]), L[8]);
        sh.z[k] = tr.re / (T)3;
        if (NF == 12) sh.z[k + 6] = tr.im / (T)3;
    }
    if (DERIV) {
        C V[9], N[9], H[9];
        m_mul<T, false, false>(V, st.U, st.S);
        // d Tr(S_k U)/3 = (i/3) Tr(e_b U S_k)
        SNF_UNROLL
        for (int e = 0; e < SNF_GEN; ++e) {
            const C t = res_trace_eb(e, V);
            sh.dz[e][k] = -t.im / (T)3;
            if (NF == 12) sh.dz[e][k + 6] = t.re / (T)3;
        }
        SNF_UNROLL
        for (int i = 0; i < 3; ++i) {
            SNF_UNROLL
            for (int j = 0; j < 3; ++j) N[3 * i + j] = c_conj(V[3 * j + i]);
        }
        res_qmap(N, H);
        SNF_UNROLL
        for (int e = 0; e < SNF_GEN; ++e) sh.qri[k][e] = snf_coord(e, H).re;
        SNF_UNROLL
        for (int e = 0; e < 9; ++e) N[e] = c_i(N[e]);
        res_qmap(N, H);
        SNF_UNROLL
        for (int e = 0; e < SNF_GEN; ++e) sh.qri[k][SNF_GEN + e] = snf_coord(e, H).re;
    }
}

// Lane k < 6: the weights w_k (and w_{k+6}) = lin + quad z of staple k's class (0 without a class), alpha_k
// (res_alpha) and alpha_k S_k^dagger
template <typename T, int NF, bool QUAD>
SNF_HD void res_p_weights(const ResLinksArgs& a, int64_t b, int64_t s, int k, T delta, const ResLane<T>& st,
                          ResShared<T>& sh) {
    typedef SnfC<T> C;
    if (k >= 6) return;
    const int c = static_cast<const int32_t*>(a.cls)[s * 6 + k];
    const T* lin = static_cast<const T*>(a.lin);
    const T* quad = static_cast<const T*>(a.quad);
    T w[2] = {0, 0};
    SNF_UNROLL
    for (int h = 0; h < NF / 6; ++h) {
        if (c < 0) continue;
        const int64_t row = res_row<T>(a, b, c, k + 6 * h);
        T acc = 0;
        if (QUAD) {
            const T* q = quad + row * NF;
            SNF_UNROLL
            for (int g = 0; g < NF; ++g) acc += q[g] * sh.z[g];
        }
        w[h] = lin[row] + acc;
    }
    const T wi = NF == 12 ? w[1] : (T)0;
    const C al = c_make<T>((delta * w[0]) / (T)3, (delta * -wi) / (T)3);
    SNF_UNROLL
    for (int i = 0; i < 3; ++i) {
        SNF_UNROLL
        for (int j = 0; j < 3; ++j) sh.u.cpart[k][3 * i + j] = c_mul(al, c_conj(st.S[3 * j + i]));
    }
}

// X = exp(iQ) of the staple sum C = sum_k alpha_k S_k^dagger at st.U (Om = C U^dagger); with `keep` the
// quantities of the Jacobian (Om, Q, X, f, the polynomial vectors v1, v0) go to shared memory
template <typename T>
SNF_HD void res_p_map(const ResLane<T>& st, ResShared<T>& sh, SnfC<T> X[9], bool keep) {
    typedef SnfC<T> C;
    C Cs[9];
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) Cs[e] = c_make<T>(0, 0);
    SNF_UNROLL
    for (int k = 0; k < 6; ++k) {
        SNF_UNROLL
        for (int e = 0; e < 9; ++e) Cs[e] = c_add(Cs[e], sh.u.cpart[k][e]);
    }
    C Om[9], Q[9], Q2[9];
    m_mul<T, false, true>(Om, Cs, st.U);
    T c1, c0;
    snf_q(Om, Q, Q2, &c1, &c0);
    C f[3], b1[3], b2[3], unused[3];
    snf_coefficients<T, 1>(c0, c1, f, b1, b2, unused, unused, unused);
    snf_exp(f, Q, Q2, X);
    if (keep) {
        T v1[SNF_GEN], v0[SNF_GEN], gq[4];
        snf_poly(f, b1, b2, c1, c0, Q, Q2, v1, v0, gq);
        SNF_UNROLL
        for (int e = 0; e < 9; ++e) {
            sh.Om[e] = Om[e];
            sh.Q[e] = Q[e];
            sh.X[e] = X[e];
        }
        SNF_UNROLL
        for (int e = 0; e < 3; ++e) sh.f[e] = f[e];
        SNF_UNROLL
        for (int e = 0; e < SNF_GEN; ++e) {
            sh.v1[e] = v1[e];
            sh.v0[e] = v0[e];
        }
    }
}

// Lane bb: column bb of 1 + B (res_column), with the change of C along e_bb when DERIV: dw = quad dz(bb),
// dq = sum_k Re(dalpha_k) Qmap(V_k^dagger) + Im(dalpha_k) Qmap(i V_k^dagger) in coordinates
template <typename T, int NF, bool DERIV>
SNF_HD void res_p_column(const ResLinksArgs& a, int64_t b, int64_t s, int bb, T delta, ResShared<T>& sh) {
    typedef SnfC<T> C;
    T dq[SNF_GEN];
    if (DERIV) {
        const int32_t* cls = static_cast<const int32_t*>(a.cls) + s * 6;
        const T* quad = static_cast<const T*>(a.quad);
        T dw[NF];
        SNF_UNROLL
        for (int f = 0; f < NF; ++f) {
            const int c = cls[f % 6];
            T acc = 0;
            if (c >= 0) {
                const T* q = quad + res_row<T>(a, b, c, f) * NF;
                SNF_UNROLL
                for (int g = 0; g < NF; ++g) acc += q[g] * sh.dz[bb][g];
            }
            dw[f] = acc;
        }
        SNF_UNROLL
        for (int e = 0; e < SNF_GEN; ++e) dq[e] = 0;
        SNF_UNROLL
        for (int k = 0; k < 6; ++k) {
            const C da = res_alpha<T, NF>(delta, dw, k);
            SNF_UNROLL
            for (int e = 0; e < SNF_GEN; ++e) dq[e] += da.re * sh.qri[k][e] + da.im * sh.qri[k][SNF_GEN + e];
        }
    }
    T v[SNF_GEN];
    res_column<T>(bb, sh.Om, sh.Q, sh.X, sh.f, sh.v1, sh.v0, DERIV ? dq : nullptr, v);
    SNF_UNROLL
    for (int r = 0; r < SNF_GEN; ++r) sh.u.col[bb][r] = v[r];
}

// log|det(1 + B)| from the columns in shared memory: LU with partial pivoting, column by column (left-looking),
// as snf_stout_step; clamped below at log(1e-12) as torch (log(clamp(|det|, min=1e-12)), a NaN stays NaN)
template <typename T>
SNF_HD T res_p_lu(const ResShared<T>& sh) {
    T L[SNF_GEN][SNF_GEN];
    int piv[SNF_GEN];
    T det = 1;
    bool singular = false;
    SNF_UNROLL
    for (int bb = 0; bb < SNF_GEN; ++bb) {
        T v[SNF_GEN];
        SNF_UNROLL
        for (int r = 0; r < SNF_GEN; ++r) v[r] = sh.u.col[bb][r];
        SNF_UNROLL
        for (int k = 0; k < SNF_GEN; ++k) {
            SNF_UNROLL
            for (int r = 0; r < SNF_GEN; ++r) {
                if (k < bb && r > k && piv[k] == r) { const T t = v[k]; v[k] = v[r]; v[r] = t; }
            }
        }
        SNF_UNROLL
        for (int k = 0; k < SNF_GEN; ++k) {
            SNF_UNROLL
            for (int i = 0; i < SNF_GEN; ++i) {
                if (k < bb && i > k) v[i] -= L[i][k] * v[k];
            }
        }
        int p = bb;
        T vmax = fabs(v[bb]);
        SNF_UNROLL
        for (int r = 0; r < SNF_GEN; ++r) {
            if (r > bb && fabs(v[r]) > vmax) { vmax = fabs(v[r]); p = r; }
        }
        piv[bb] = p;
        SNF_UNROLL
        for (int r = 0; r < SNF_GEN; ++r) {
            if (r > bb && p == r) {
                const T t = v[bb]; v[bb] = v[r]; v[r] = t;
                SNF_UNROLL
                for (int k = 0; k < SNF_GEN; ++k) {
                    if (k < bb) { const T l = L[bb][k]; L[bb][k] = L[r][k]; L[r][k] = l; }
                }
            }
        }
        singular = singular || v[bb] == (T)0;
        det *= v[bb];
        const T inv = singular ? (T)0 : (T)1 / v[bb];
        SNF_UNROLL
        for (int i = 0; i < SNF_GEN; ++i) {
            if (i > bb) L[i][bb] = v[i] * inv;
        }
    }
    const T adet = fabs(det);
    if (singular || adet < (T)1e-12) return log((T)1e-12);
    return log(adet);
}

// One fixed-point iteration of the inverse, on every lane (they all hold the same iterate): X(U), the residual
// max_ij |X(U) U - U'|_ij (NaN if an entry is NaN), and U <- X^dagger U' unless it is <= tol or it = max_iter
template <typename T>
SNF_HD void res_p_iterate(const ResLinksArgs& a, int64_t tid, ResLane<T>& st, ResShared<T>& sh) {
    typedef SnfC<T> C;
    C X[9], XU[9], Up[9];
    res_p_map<T>(st, sh, X, false);
    m_mul<T, false, false>(XU, X, st.U);
    m_load(Up, static_cast<const C*>(a.U) + 9 * tid);
    T residual = 0;
    bool nan = false;
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) {
        const T d = hypot(XU[e].re - Up[e].re, XU[e].im - Up[e].im);
        nan = nan || d != d;
        residual = d > residual ? d : residual;
    }
    if (nan) residual = (T)NAN;
    st.residual = residual;
    st.done = residual <= (T)a.tol || st.it >= a.max_iter;
    if (st.done) return;
    C Un[9];
    m_mul<T, true, false>(Un, X, Up);
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) st.U[e] = Un[e];
    ++st.it;
}

#ifdef __CUDACC__
// a phase: this lane runs it, then the eight lanes of the link synchronize (the host half of the CUDA build only
// type-checks these functions)
#ifdef __CUDA_ARCH__
#define RES_SYNC __syncwarp(gmask);
#else
#define RES_SYNC (void)gmask;
#endif
#define RES_PHASE(...) { __VA_ARGS__ } RES_SYNC
#define RES_LANE0 st
#define RES_DRIVER_ARGS int lane, unsigned gmask, ResLane<T>& st
#else
// a phase: the eight lanes run it one after the other
#define RES_PHASE(...) for (int lane = 0; lane < RES_LANES; ++lane) { ResLane<T>& st = lanes[lane]; (void)st; __VA_ARGS__ }
#define RES_LANE0 lanes[0]
#define RES_DRIVER_ARGS ResLane<T>* lanes
#endif

// The step of link tid = b n + s: U' to a.out (possibly a.U itself), log|det J| to a.logdet (with a.jacobian)
template <typename T, int NF, bool QUAD>
SNF_HD void res_coop_step(const ResLinksArgs& a, int64_t tid, ResShared<T>& sh, RES_DRIVER_ARGS) {
    typedef SnfC<T> C;
    const int64_t b = tid / a.n, s = tid % a.n;
    const T delta = static_cast<const T*>(a.delta)[b];
    // the derivative of C enters only with the quadratic term
    const bool deriv = a.jacobian && QUAD;
    RES_PHASE(
        m_load(st.U, static_cast<const C*>(a.U) + 9 * tid);
        if (deriv) res_p_staple<T, NF, true>(a, b, s, lane, true, st, sh);
        else res_p_staple<T, NF, false>(a, b, s, lane, true, st, sh);
    )
    RES_PHASE(res_p_weights<T, NF, QUAD>(a, b, s, lane, delta, st, sh);)
    // every lane has read U before lane 0 writes U' (out may be a.U)
    RES_PHASE(
        if (lane == 0) {
            C X[9], Up[9];
            res_p_map<T>(st, sh, X, a.jacobian != 0);
            m_mul<T, false, false>(Up, X, st.U);
            C* out = static_cast<C*>(a.out) + 9 * tid;
            SNF_UNROLL
            for (int e = 0; e < 9; ++e) out[e] = Up[e];
        }
    )
    if (!a.jacobian) return;
    RES_PHASE(
        if (deriv) res_p_column<T, NF, true>(a, b, s, lane, delta, sh);
        else res_p_column<T, NF, false>(a, b, s, lane, delta, sh);
    )
    RES_PHASE(if (lane == 0) static_cast<T*>(a.logdet)[tid] = res_p_lu<T>(sh);)
}

// The inverse of link tid: U with X(U) U = U' to a.out, the residual and the iterations, and -log|det J| of the
// step at U to a.logdet (with a.jacobian)
template <typename T, int NF, bool QUAD>
SNF_HD void res_coop_inverse(const ResLinksArgs& a, int64_t tid, ResShared<T>& sh, RES_DRIVER_ARGS) {
    typedef SnfC<T> C;
    const int64_t b = tid / a.n, s = tid % a.n;
    const T delta = static_cast<const T*>(a.delta)[b];
    RES_PHASE(
        m_load(st.U, static_cast<const C*>(a.U) + 9 * tid);
        st.it = 0;
        st.residual = 0;
        st.done = false;
        if (lane < 6) m_load(st.S, res_staple<T>(a, b, s, lane));
    )
    for (;;) {
        RES_PHASE(res_p_staple<T, NF, false>(a, b, s, lane, false, st, sh);)
        RES_PHASE(res_p_weights<T, NF, QUAD>(a, b, s, lane, delta, st, sh);)
        RES_PHASE(res_p_iterate<T>(a, tid, st, sh);)
        if (RES_LANE0.done) break;
    }
    RES_PHASE(
        if (lane == 0) {
            static_cast<T*>(a.residual)[tid] = st.residual;
            static_cast<int32_t*>(a.iterations)[tid] = st.it;
            C* out = static_cast<C*>(a.out) + 9 * tid;
            SNF_UNROLL
            for (int e = 0; e < 9; ++e) out[e] = st.U[e];
        }
    )
    if (!a.jacobian) return;
    RES_PHASE(res_p_staple<T, NF, QUAD>(a, b, s, lane, false, st, sh);)
    RES_PHASE(res_p_weights<T, NF, QUAD>(a, b, s, lane, delta, st, sh);)
    RES_PHASE(
        if (lane == 0) {
            C X[9];
            res_p_map<T>(st, sh, X, true);
        }
    )
    RES_PHASE(res_p_column<T, NF, QUAD>(a, b, s, lane, delta, sh);)
    RES_PHASE(if (lane == 0) static_cast<T*>(a.logdet)[tid] = -res_p_lu<T>(sh);)
}

// ---------------------------------------------------------------------------------------------------
// The oriented staples of the moving links (ResidualNormalizingFlows._selected_staples), with the frozen-link
// convolution of residual_n_pt = 1 evaluated where the staples read it
// ---------------------------------------------------------------------------------------------------

struct ResStaplesArgs {
    const void* field;      // (batch, nlinks, 3, 3) complex: the links of the patch, direction-major (D * V)
    const void* moving;     // (nlinks,) uint8: the links of the mask, zero in the convolution (n_pt = 1), or null
    const void* tables;     // (nlinks, 3, 6) int32: the table of sun.staples_at of every link, per other direction
    const void* links;      // (n,) int32: flat ids of the moving links (mu * V + site)
    const void* eta;        // (4, 3) real, or (batch, 4, 3) one set per chain (eta_stride 12): the convolution
                            // weights of the step (n_pt = 1), or null (n_pt = 0)
    void* staples;          // (batch, 6, n, 3, 3) complex: the oriented staples (written)
    void* parts;            // (batch, n, 6, 3, 3, 3, 3) complex scratch (n_pt = 1): the terms nu of the convolution
                            // of link j of staple k of moving link s, eta[d][nu] (upper_nu + lower_nu)
    int64_t batch, n, nlinks;
    int64_t eta_stride;     // 0: one set of weights for every chain; 12: eta[b] for chain b
    int32_t dtype, device;
};

// link `id` of chain b as the convolution reads it: zero on a moving link (n_pt = 1), the link otherwise
template <typename T>
SNF_HD void res_raw(const ResStaplesArgs& a, int64_t b, int32_t id, SnfC<T> M[9]) {
    if (a.moving != nullptr && static_cast<const uint8_t*>(a.moving)[id]) {
        SNF_UNROLL
        for (int e = 0; e < 9; ++e) M[e] = c_make<T>(0, 0);
        return;
    }
    m_load(M, static_cast<const SnfC<T>*>(a.field) + (b * a.nlinks + id) * 9);
}

// the upper (lower = false) or lower staple of the table t (sun.staples_at): upper = (L0 L1^dagger) L2^dagger,
// lower = (L3^dagger L4^dagger) L5, from the links as `res_raw` reads them
template <typename T>
SNF_HD void res_raw_staple(const ResStaplesArgs& a, int64_t b, const int32_t* t, bool lower, SnfC<T> out[9]) {
    typedef SnfC<T> C;
    C A[9], B[9], P[9];
    if (!lower) {
        res_raw<T>(a, b, t[0], A);
        res_raw<T>(a, b, t[1], B);
        m_mul<T, false, true>(P, A, B);
        res_raw<T>(a, b, t[2], A);
        m_mul<T, false, true>(out, P, A);
    } else {
        res_raw<T>(a, b, t[3], A);
        res_raw<T>(a, b, t[4], B);
        m_mul<T, true, true>(P, A, B);
        res_raw<T>(a, b, t[5], A);
        m_mul<T, false, false>(out, P, A);
    }
}

// term nu of the convolution of link `id` (n_pt = 1): eta[d][nu] (upper_nu + lower_nu), d its direction
template <typename T>
SNF_HD void res_conv_term(const ResStaplesArgs& a, int64_t b, int32_t id, int nu, SnfC<T>* term) {
    typedef SnfC<T> C;
    const int64_t V = a.nlinks / 4;
    const int d = (int)(id / V);
    const T* eta = static_cast<const T*>(a.eta) + b * a.eta_stride + 3 * d;
    const int32_t* t = static_cast<const int32_t*>(a.tables) + ((int64_t)id * 3 + nu) * 6;
    C up[9], lo[9];
    res_raw_staple<T>(a, b, t, false, up);
    res_raw_staple<T>(a, b, t, true, lo);
    const C e = c_make<T>(eta[nu], 0);
    SNF_UNROLL
    for (int k = 0; k < 9; ++k) term[k] = c_mul(e, c_add(up[k], lo[k]));
}

// link `id` after the convolution of n_pt = 1 from its three terms: raw + (term_0 + term_1 + term_2)^dagger
// (ResidualNormalizingFlows._selected_staples)
template <typename T>
SNF_HD void res_conv_parts(const ResStaplesArgs& a, int64_t b, int32_t id, const SnfC<T>* parts, SnfC<T> out[9]) {
    typedef SnfC<T> C;
    res_raw<T>(a, b, id, out);
    C upd[9], term[9];
    m_load(upd, parts);
    SNF_UNROLL
    for (int nu = 1; nu < 3; ++nu) {
        m_load(term, parts + 9 * nu);
        SNF_UNROLL
        for (int k = 0; k < 9; ++k) upd[k] = c_add(upd[k], term[k]);
    }
    SNF_UNROLL
    for (int i = 0; i < 3; ++i) {
        SNF_UNROLL
        for (int j = 0; j < 3; ++j) out[3 * i + j] = c_add(out[3 * i + j], c_conj(upd[3 * j + i]));
    }
}

// link j of staple k (= 2 nu + lower) of moving link s: entry 3 (k % 2) + j of its table for direction k / 2
SNF_HD int32_t res_staple_link(const ResStaplesArgs& a, int64_t s, int k, int j) {
    const int32_t id = static_cast<const int32_t*>(a.links)[s];
    return static_cast<const int32_t*>(a.tables)[((int64_t)id * 3 + k / 2) * 6 + 3 * (k % 2) + j];
}

// the staple from its three links M_0, M_1, M_2: (M_0 M_1^dagger) M_2^dagger (upper, k even) or
// (M_0^dagger M_1^dagger) M_2 (lower), as sun.staples_at
template <typename T>
SNF_HD void res_staple_product(int k, const SnfC<T> M0[9], const SnfC<T> M1[9], const SnfC<T> M2[9],
                               SnfC<T>* out) {
    typedef SnfC<T> C;
    C P[9], R[9];
    if (k % 2 == 0) {
        m_mul<T, false, true>(P, M0, M1);
        m_mul<T, false, true>(R, P, M2);
    } else {
        m_mul<T, true, true>(P, M0, M1);
        m_mul<T, false, false>(R, P, M2);
    }
    SNF_UNROLL
    for (int e = 0; e < 9; ++e) out[e] = R[e];
}

// n_pt = 0: one staple per thread from the links themselves, tid = (b * 6 + k) * n + s
template <typename T>
SNF_HD void res_staple_one(const ResStaplesArgs& a, int64_t tid) {
    typedef SnfC<T> C;
    const int64_t s = tid % a.n, bk = tid / a.n;
    const int k = (int)(bk % 6);
    const int64_t b = bk / 6;
    C M0[9], M1[9], M2[9];
    res_raw<T>(a, b, res_staple_link(a, s, k, 0), M0);
    res_raw<T>(a, b, res_staple_link(a, s, k, 1), M1);
    res_raw<T>(a, b, res_staple_link(a, s, k, 2), M2);
    res_staple_product<T>(k, M0, M1, M2, static_cast<C*>(a.staples) + tid * 9);
}

// n_pt = 1, first pass: one term of the convolution per thread, tid = (((b n + s) 6 + k) 3 + j) 3 + nu. A call
// has a few thousand staples: spreading the eighteen staple products of every staple over 54 threads is what
// shortens it (the links shared by neighbouring staples are few, ~17%, and are not merged)
template <typename T>
SNF_HD void res_part_one(const ResStaplesArgs& a, int64_t tid) {
    const int nu = (int)(tid % 3);
    const int j = (int)((tid / 3) % 3);
    const int k = (int)((tid / 9) % 6);
    const int64_t bs = tid / 54;
    const int64_t s = bs % a.n, b = bs / a.n;
    res_conv_term<T>(a, b, res_staple_link(a, s, k, j), nu, static_cast<SnfC<T>*>(a.parts) + tid * 9);
}

// n_pt = 1, second pass: one staple per thread from the convolved links, tid = (b * 6 + k) * n + s
template <typename T>
SNF_HD void res_staple_conv_one(const ResStaplesArgs& a, int64_t tid) {
    typedef SnfC<T> C;
    const int64_t s = tid % a.n, bk = tid / a.n;
    const int k = (int)(bk % 6);
    const int64_t b = bk / 6;
    const C* parts = static_cast<const C*>(a.parts) + ((b * a.n + s) * 6 + k) * 81;
    C M0[9], M1[9], M2[9];
    res_conv_parts<T>(a, b, res_staple_link(a, s, k, 0), parts, M0);
    res_conv_parts<T>(a, b, res_staple_link(a, s, k, 1), parts + 27, M1);
    res_conv_parts<T>(a, b, res_staple_link(a, s, k, 2), parts + 54, M2);
    res_staple_product<T>(k, M0, M1, M2, static_cast<C*>(a.staples) + tid * 9);
}

#ifdef __CUDACC__
template <typename T>
__global__ void __launch_bounds__(SNF_THREADS) res_staples_kernel(const ResStaplesArgs a) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < a.batch * 6 * a.n) res_staple_one<T>(a, tid);
}

template <typename T>
__global__ void __launch_bounds__(SNF_THREADS) res_parts_kernel(const ResStaplesArgs a) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < a.batch * a.n * 54) res_part_one<T>(a, tid);
}

template <typename T>
__global__ void __launch_bounds__(SNF_THREADS) res_staples_conv_kernel(const ResStaplesArgs a) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < a.batch * 6 * a.n) res_staple_conv_one<T>(a, tid);
}
#endif

static int res_staples_launch(const ResStaplesArgs& a, void* stream) {
    if (a.dtype != 0) return -1;
    const int64_t total = a.batch * 6 * a.n;
    if (total == 0) return 0;
    const bool conv = a.eta != nullptr;
#ifdef __CUDACC__
    const int64_t blocks = (total + SNF_THREADS - 1) / SNF_THREADS;
    if (conv) {
        const int64_t parts = (a.batch * a.n * 54 + SNF_THREADS - 1) / SNF_THREADS;
        res_parts_kernel<double><<<(unsigned)parts, SNF_THREADS, 0, (cudaStream_t)stream>>>(a);
        res_staples_conv_kernel<double><<<(unsigned)blocks, SNF_THREADS, 0, (cudaStream_t)stream>>>(a);
    } else {
        res_staples_kernel<double><<<(unsigned)blocks, SNF_THREADS, 0, (cudaStream_t)stream>>>(a);
    }
    return (int)cudaGetLastError();
#else
    (void)stream;
    if (conv) {
        for (int64_t tid = 0; tid < a.batch * a.n * 54; ++tid) res_part_one<double>(a, tid);
        for (int64_t tid = 0; tid < total; ++tid) res_staple_conv_one<double>(a, tid);
    } else {
        for (int64_t tid = 0; tid < total; ++tid) res_staple_one<double>(a, tid);
    }
    return 0;
#endif
}

#ifdef __CUDACC__
template <typename T, int NF, bool QUAD, bool INVERSE>
__global__ void __launch_bounds__(RES_COOP_THREADS) res_coop_kernel(const ResLinksArgs a) {
    __shared__ ResShared<T> sh[RES_COOP_THREADS / RES_LANES];
    const int lane = (int)(threadIdx.x % RES_LANES), group = (int)(threadIdx.x / RES_LANES);
    const int64_t tid = (int64_t)blockIdx.x * (RES_COOP_THREADS / RES_LANES) + group;
    // the eight lanes of a link leave together; the other links of the warp synchronize on their own masks
    if (tid >= a.batch * a.n) return;
    const unsigned gmask = 0xFFu << (threadIdx.x & 24u);
    ResLane<T> st;
    if (INVERSE) res_coop_inverse<T, NF, QUAD>(a, tid, sh[group], lane, gmask, st);
    else res_coop_step<T, NF, QUAD>(a, tid, sh[group], lane, gmask, st);
}
#endif

template <typename T, int NF, bool QUAD>
static int res_launch(const ResLinksArgs& a, void* stream, bool inverse) {
    const int64_t total = a.batch * a.n;
    if (total == 0) return 0;
#ifdef __CUDACC__
    const int64_t per_block = RES_COOP_THREADS / RES_LANES;
    const int64_t blocks = (total + per_block - 1) / per_block;
    if (inverse) res_coop_kernel<T, NF, QUAD, true><<<(unsigned)blocks, RES_COOP_THREADS, 0, (cudaStream_t)stream>>>(a);
    else res_coop_kernel<T, NF, QUAD, false><<<(unsigned)blocks, RES_COOP_THREADS, 0, (cudaStream_t)stream>>>(a);
    return (int)cudaGetLastError();
#else
    (void)stream;
    ResShared<T> sh;
    ResLane<T> lanes[RES_LANES];
    for (int64_t tid = 0; tid < total; ++tid) {
        if (inverse) res_coop_inverse<T, NF, QUAD>(a, tid, sh, lanes);
        else res_coop_step<T, NF, QUAD>(a, tid, sh, lanes);
    }
    return 0;
#endif
}

static int res_dispatch(const ResLinksArgs& a, void* stream, bool inverse) {
    if (a.dtype != 0) return -1;
    const bool quad = a.quad != nullptr;
    if (a.nfeat == 12) return quad ? res_launch<double, 12, true>(a, stream, inverse) : res_launch<double, 12, false>(a, stream, inverse);
    if (a.nfeat == 6) return quad ? res_launch<double, 6, true>(a, stream, inverse) : res_launch<double, 6, false>(a, stream, inverse);
    return -2;
}

static int res_load_kernels(void) {
#ifdef __CUDACC__
    cudaFuncAttributes attr;
    int err = 0;
    const void* kernels[] = {
        (const void*)res_coop_kernel<double, 12, true, false>, (const void*)res_coop_kernel<double, 12, false, false>,
        (const void*)res_coop_kernel<double, 6, true, false>, (const void*)res_coop_kernel<double, 6, false, false>,
        (const void*)res_coop_kernel<double, 12, true, true>, (const void*)res_coop_kernel<double, 12, false, true>,
        (const void*)res_coop_kernel<double, 6, true, true>, (const void*)res_coop_kernel<double, 6, false, true>,
        (const void*)res_staples_kernel<double>, (const void*)res_parts_kernel<double>,
        (const void*)res_staples_conv_kernel<double>,
    };
    for (int i = 0; i < 11 && !err; ++i) err = (int)cudaFuncGetAttributes(&attr, kernels[i]);
    return err;
#else
    return 0;
#endif
}

extern "C" {
int res_args_size(void) { return (int)sizeof(ResLinksArgs); }
int res_staples_args_size(void) { return (int)sizeof(ResStaplesArgs); }

int res_is_cuda(void) {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

int res_init(int device) {
    SNF_ON_DEVICE(device, res_load_kernels())
}

// 0 on success, -1 unsupported dtype, -2 unsupported number of features, a cudaError_t code otherwise
int res_links(const ResLinksArgs* a, void* stream) {
    SNF_ON_DEVICE(a->device, res_dispatch(*a, stream, false))
}

int res_links_inverse(const ResLinksArgs* a, void* stream) {
    SNF_ON_DEVICE(a->device, res_dispatch(*a, stream, true))
}

int res_staples(const ResStaplesArgs* a, void* stream) {
    SNF_ON_DEVICE(a->device, res_staples_launch(*a, stream))
}

const char* res_error_string(int code) {
    if (code == -1) return "unsupported dtype";
    if (code == -2) return "unsupported number of features (6 or 12)";
#ifdef __CUDACC__
    return cudaGetErrorString((cudaError_t)code);
#else
    return code == 0 ? "no error" : "unknown error";
#endif
}
}
"""

KERNEL_SOURCE = fs.KERNEL_SOURCE + _RES_SOURCE


class _ResArgs(ctypes.Structure):
    # ctypes mirror of ResLinksArgs
    _fields_ = [
        ('U', ctypes.c_void_p),
        ('staples', ctypes.c_void_p),
        ('lin', ctypes.c_void_p),
        ('quad', ctypes.c_void_p),
        ('delta', ctypes.c_void_p),
        ('cls', ctypes.c_void_p),
        ('out', ctypes.c_void_p),
        ('logdet', ctypes.c_void_p),
        ('residual', ctypes.c_void_p),
        ('iterations', ctypes.c_void_p),
        ('batch', ctypes.c_int64),
        ('n', ctypes.c_int64),
        ('tol', ctypes.c_double),
        ('ncls', ctypes.c_int32),
        ('nfeat', ctypes.c_int32),
        ('max_iter', ctypes.c_int32),
        ('jacobian', ctypes.c_int32),
        ('dtype', ctypes.c_int32),
        ('device', ctypes.c_int32),
    ]


class _StaplesArgs(ctypes.Structure):
    # ctypes mirror of ResStaplesArgs
    _fields_ = [
        ('field', ctypes.c_void_p),
        ('moving', ctypes.c_void_p),
        ('tables', ctypes.c_void_p),
        ('links', ctypes.c_void_p),
        ('eta', ctypes.c_void_p),
        ('staples', ctypes.c_void_p),
        ('parts', ctypes.c_void_p),
        ('batch', ctypes.c_int64),
        ('n', ctypes.c_int64),
        ('nlinks', ctypes.c_int64),
        ('eta_stride', ctypes.c_int64),
        ('dtype', ctypes.c_int32),
        ('device', ctypes.c_int32),
    ]


class _Backend(fused._Backend):
    # The loaded residual library: run_links(args, stream) for the step, run_inverse(args, stream) for its inverse.
    SOURCE = KERNEL_SOURCE
    NAME = 'neoqcd_residual'
    INIT = 'res_init'

    def __init__(self, target, path):
        self.target = target
        self.path = str(path)
        lib = ctypes.CDLL(self.path)
        for name in ('res_args_size', 'res_staples_args_size', 'res_is_cuda'):
            getattr(lib, name).restype = ctypes.c_int
        for name in ('res_links', 'res_links_inverse'):
            getattr(lib, name).argtypes = [ctypes.POINTER(_ResArgs), ctypes.c_void_p]
            getattr(lib, name).restype = ctypes.c_int
        lib.res_staples.argtypes = [ctypes.POINTER(_StaplesArgs), ctypes.c_void_p]
        lib.res_staples.restype = ctypes.c_int
        if lib.res_staples_args_size() != ctypes.sizeof(_StaplesArgs):
            raise fused.BackendUnavailable(f'argument layout mismatch (residual staples): library '
                                           f'{lib.res_staples_args_size()} bytes, ctypes {ctypes.sizeof(_StaplesArgs)}')
        lib.res_init.argtypes = [ctypes.c_int]
        lib.res_init.restype = ctypes.c_int
        lib.res_error_string.argtypes = [ctypes.c_int]
        lib.res_error_string.restype = ctypes.c_char_p
        if lib.res_args_size() != ctypes.sizeof(_ResArgs):
            raise fused.BackendUnavailable(f'argument layout mismatch (residual): library {lib.res_args_size()} '
                                           f'bytes, ctypes {ctypes.sizeof(_ResArgs)}')
        if bool(lib.res_is_cuda()) != (target == 'cuda'):
            raise fused.BackendUnavailable(f'library {self.path} is not a {target} build')
        self._lib = lib
        self._prepared = set()

    def error_string(self, code):
        return self._lib.res_error_string(code).decode(errors='replace')

    def _check(self, code):
        if code != 0:
            raise RuntimeError(f'fused residual ({self.target}) failed: code {code}: {self.error_string(code)}')

    def run_links(self, args, stream):
        self._check(self._lib.res_links(ctypes.byref(args), stream))

    def run_inverse(self, args, stream):
        self._check(self._lib.res_links_inverse(ctypes.byref(args), stream))

    def run_staples(self, args, stream):
        self._check(self._lib.res_staples(ctypes.byref(args), stream))


def load_backend(target, device=None):
    # The residual library for target 'cuda' or 'cpu' (the emulation): fused.load_backend
    return fused.load_backend(target, device, _Backend)


def backend_status(target, device=None):
    # (available, library path or the reason why not)
    return fused.backend_status(target, device, _Backend)


def _args(U, staples, lin, quad, delta, cls, out, logdet, jacobian):
    """The ctypes arguments of one call, after the shape checks. U: (batch, n, 3, 3); staples: (batch, 6, n, 3, 3);
    lin: (batch, ncls, nfeat); quad: (batch, ncls, nfeat, nfeat) or None; delta: (batch,); cls: (n, 6) int32."""
    batch, n = U.shape[0], U.shape[1]
    if U.dtype != torch.complex128 or U.shape[2:] != (3, 3) or U.dim() != 4:
        raise ValueError('fused residual: links must be complex128 of shape (batch, n, 3, 3)')
    if staples.dtype != torch.complex128 or tuple(staples.shape) != (batch, 6, n, 3, 3):
        raise ValueError(f'fused residual: staples must be complex128 of shape {(batch, 6, n, 3, 3)}, '
                         f'got {tuple(staples.shape)}')
    if lin.dtype != torch.float64 or lin.dim() != 3 or lin.shape[0] != batch or lin.shape[2] not in (6, 12):
        raise ValueError('fused residual: lin must be float64 of shape (batch, classes, 6 or 12)')
    ncls, nfeat = lin.shape[1], lin.shape[2]
    if quad is not None and (quad.dtype != torch.float64 or tuple(quad.shape) != (batch, ncls, nfeat, nfeat)):
        raise ValueError(f'fused residual: quad must be float64 of shape {(batch, ncls, nfeat, nfeat)}')
    if delta.dtype != torch.float64 or tuple(delta.shape) != (batch,):
        raise ValueError(f'fused residual: delta must be float64 of shape ({batch},)')
    if cls.dtype != torch.int32 or tuple(cls.shape) != (n, 6):
        raise ValueError(f'fused residual: cls must be int32 of shape ({n}, 6)')
    a = _ResArgs()
    a.U, a.staples, a.lin = U.data_ptr(), staples.data_ptr(), lin.data_ptr()
    a.quad = quad.data_ptr() if quad is not None else None
    a.delta, a.cls, a.out, a.logdet = delta.data_ptr(), cls.data_ptr(), out.data_ptr(), logdet.data_ptr()
    a.batch, a.n, a.ncls, a.nfeat = batch, n, ncls, nfeat
    a.jacobian = int(bool(jacobian))
    a.dtype, a.device = 0, fs._device_index(U.device)
    return a


def residual_links(U, staples, lin, quad, delta, cls, jacobian=True, backend=None):
    """The residual step of links U (batch, n, 3, 3) with their oriented staples (batch, 6, n, 3, 3) through the
    kernel, on the device of U (CUDA, or the CPU emulation): (U', log|det J| per link (batch, n), clamped below at
    log 1e-12; None without `jacobian`). lin (batch, ncls, nfeat) and quad (batch, ncls, nfeat, nfeat) (or None) are
    the coefficients per class, cls (n, 6) int32 the class of each staple slot (-1: none), delta (batch,)."""
    device = U.device
    backend = load_backend(fs._target(device), device) if backend is None else backend
    U, staples = fs._plain(U, device), fs._plain(staples, device)
    lin = fs._plain(lin, device)
    quad = fs._plain(quad, device) if quad is not None else None
    delta, cls = fs._plain(delta, device), fs._plain(cls, device)
    out = torch.empty_like(U)
    logdet = torch.empty(U.shape[:2], dtype=torch.float64, device=device)
    a = _args(U, staples, lin, quad, delta, cls, out, logdet, jacobian)
    backend.run_links(a, fs._stream(device))
    return out, (logdet if jacobian else None)


def residual_links_inverse(Up, staples, lin, quad, delta, cls, tol=1e-12, max_iter=100, jacobian=True, backend=None):
    """The inverse of residual_links at fixed staples: the fixed point U = X(U)^dagger U' per link, stopped at the
    first iteration with max_ij |X(U) U - U'| <= tol or at max_iter. Returns (U, log|det| of the inverse map per link
    = -log|det J| of the step at U (None without `jacobian`), the residual per link (NaN if an entry is NaN), the
    iterations per link (int32))."""
    device = Up.device
    max_iter = int(max_iter)
    if not 0 <= max_iter < 2**31:
        raise ValueError(f'max_iter = {max_iter}: expected a non-negative int32')
    backend = load_backend(fs._target(device), device) if backend is None else backend
    Up, staples = fs._plain(Up, device), fs._plain(staples, device)
    lin = fs._plain(lin, device)
    quad = fs._plain(quad, device) if quad is not None else None
    delta, cls = fs._plain(delta, device), fs._plain(cls, device)
    U = torch.empty_like(Up)
    logdet = torch.empty(Up.shape[:2], dtype=torch.float64, device=device)
    residual = torch.empty_like(logdet)
    iterations = torch.empty(Up.shape[:2], dtype=torch.int32, device=device)
    a = _args(Up, staples, lin, quad, delta, cls, U, logdet, jacobian)
    a.residual, a.iterations = residual.data_ptr(), iterations.data_ptr()
    a.tol, a.max_iter = float(tol), max_iter
    backend.run_inverse(a, fs._stream(device))
    return U, (logdet if jacobian else None), residual, iterations


def link_tables(lattice, device):
    """(D V, 3, 6) int32: for every link of a periodic box of shape `lattice` (D = 4, direction-major ids
    mu V + site), the tables of sun.staples_at for its three other directions (smearing._staple_tables)."""
    from neoqcd.smearing import _staple_tables
    V = 1
    for size in lattice:
        V *= int(size)
    sites = torch.arange(V, device=device)
    per_direction = [torch.stack(_staple_tables(tuple(lattice), d, sites, device), dim=0).permute(2, 0, 1)
                     for d in range(len(lattice))]
    return torch.cat(per_direction, dim=0).to(torch.int32).contiguous()


def residual_staples(field, links, tables, moving=None, eta=None, backend=None):
    """The oriented staples (batch, 6, n, 3, 3) of the links `links` (n,) int32 (flat ids mu V + site) of the
    patch `field` (batch, D V, 3, 3), as ResidualNormalizingFlows._selected_staples gives them: with eta (4, 3)
    float64 (residual_n_pt = 1), or (batch, 4, 3) one set per chain (residual_eta_mode hyper), every staple link is
    first convolved, raw + (sum_nu eta (upper + lower))^dagger from the links with `moving` (D V,) uint8 set to
    zero; without eta (n_pt = 0) the links themselves."""
    device = field.device
    backend = load_backend(fs._target(device), device) if backend is None else backend
    if field.dtype != torch.complex128 or field.dim() != 4 or field.shape[2:] != (3, 3):
        raise ValueError('fused residual staples: field must be complex128 of shape (batch, D V, 3, 3)')
    batch, nlinks, n = field.shape[0], field.shape[1], links.shape[0]
    if nlinks % 4 or tuple(tables.shape) != (nlinks, 3, 6) or tables.dtype != torch.int32:
        raise ValueError(f'fused residual staples: tables must be int32 of shape ({nlinks}, 3, 6)')
    if links.dtype != torch.int32 or links.dim() != 1:
        raise ValueError('fused residual staples: links must be int32 of shape (n,)')
    if (moving is None) != (eta is None):
        raise ValueError('fused residual staples: moving and eta go together (n_pt = 1) or not at all (n_pt = 0)')
    field, tables, links = fs._plain(field, device), fs._plain(tables, device), fs._plain(links, device)
    if eta is not None:
        moving, eta = fs._plain(moving, device), fs._plain(eta, device)
        if moving.dtype != torch.uint8 or tuple(moving.shape) != (nlinks,):
            raise ValueError(f'fused residual staples: moving must be uint8 of shape ({nlinks},)')
        if eta.dtype != torch.float64 or tuple(eta.shape) not in ((4, 3), (batch, 4, 3)):
            raise ValueError(f'fused residual staples: eta must be float64 of shape (4, 3) or ({batch}, 4, 3)')
    staples = torch.empty((batch, 6, n, 3, 3), dtype=field.dtype, device=device)
    # the terms of the convolution of every staple link (first pass of n_pt = 1)
    parts = torch.empty((batch, n, 6, 3, 3, 3, 3), dtype=field.dtype, device=device) if eta is not None else None
    a = _StaplesArgs()
    a.field, a.tables, a.links, a.staples = field.data_ptr(), tables.data_ptr(), links.data_ptr(), staples.data_ptr()
    a.moving = moving.data_ptr() if eta is not None else None
    a.eta = eta.data_ptr() if eta is not None else None
    a.parts = parts.data_ptr() if parts is not None else None
    a.batch, a.n, a.nlinks = batch, n, nlinks
    a.eta_stride = 12 if eta is not None and eta.dim() == 3 else 0
    a.dtype, a.device = 0, fs._device_index(device)
    backend.run_staples(a, fs._stream(device))
    return staples


def backend_for(owner, cfgs):
    """The kernel library for a call of `owner` (a smearing.ResidualNormalizingFlows) on cfgs, or None for the torch
    path: None on the CPU without owner.fused_emulate; for another N or D, another dtype, or a library that cannot be
    built or loaded, None with one RuntimeWarning per reason (owner.fused_strict raises fused.BackendUnavailable)."""
    if cfgs.device.type == 'cuda':
        target = 'cuda'
    elif cfgs.device.type == 'cpu' and getattr(owner, 'fused_emulate', False):
        target = 'cpu'
    else:
        return None
    if owner.N != 3 or owner.D != 4:
        reason = f'the kernels are written for SU(3) in D = 4, not N = {owner.N}, D = {owner.D}'
    elif cfgs.dtype != torch.complex128:
        reason = f'the kernels are instantiated for complex128 only, not {cfgs.dtype}'
    else:
        try:
            return load_backend(target, cfgs.device)
        except fused.BackendUnavailable as exc:
            reason = str(exc)
    if getattr(owner, 'fused_strict', False):
        raise fused.BackendUnavailable(reason)
    fused._warn_once(f'fused residual: {reason}; using the torch residual step')
    return None
