/* Fast clause kernel, bit-identical to ClauseBank.evaluate and ClauseBank.feedback of ggth/tm.py.
 *
 * All clause and automaton quantities are integers, and the random numbers are drawn from the PCG64 stream of the
 * NumPy generator in the same order (float32, one per clause and literal, row by row). Checked by
 * tests/check_fast.py. Built on first use by ggth/fast.py:  gcc -O3 -march=native -ffp-contract=off -shared -fPIC */
#include <stdint.h>
#include <string.h>
#ifdef __AVX512BW__
#include <immintrin.h>
#endif

typedef unsigned __int128 u128;
#define MULT ((((u128)0x2360ED051FC65DA4ULL) << 64) | 0x4385DF649FCCF645ULL)

/* bits of the negated literals of every sample, [1 - x, x], in blocks of 8 words */
void pack_samples(const uint8_t *X, int64_t B, int64_t o, int64_t W, uint64_t *P) {
    memset(P, 0, (size_t)(B * W) * 8);
    for (int64_t b = 0; b < B; b++)
        for (int64_t i = 0; i < o; i++) {
            int64_t k = X[b * o + i] ? o + i : i;
            P[b * W + (k >> 6)] |= 1ULL << (k & 63);
        }
}

/* clause outputs, c[b, j] = 1 if no included literal is false */
void eval(const uint64_t *P, const int64_t *idx, int64_t B, const uint64_t *I, const int32_t *len, int64_t n,
          int64_t W, int train, float *c) {
    for (int64_t b = 0; b < B; b++) {
        const uint64_t *p = P + (idx ? idx[b] : b) * W;
        for (int64_t j = 0; j < n; j++) {
            const uint64_t *q = I + j * W;
            uint64_t acc = 0;
            for (int64_t k = 0; k < W && !acc; k += 8) {
                uint64_t a = 0;
                for (int i = 0; i < 8; i++) a |= p[k + i] & q[k + i];
                acc = a;
            }
            c[b * n + j] = (acc == 0 && (train || len[j] > 0)) ? 1.0f : 0.0f;
        }
    }
}

static inline uint64_t out64(u128 st) {              /* XSL-RR output function of PCG64 */
    uint64_t hi = (uint64_t)(st >> 64), v = hi ^ (uint64_t)st;
    unsigned rot = (unsigned)(hi >> 58);
    return (v >> rot) | (v << ((-rot) & 63));
}

/* the next q outputs of the generator, q a multiple of 16; returns its state after them */
static u128 pcg_fill(u128 st, u128 inc, int64_t q, uint64_t *w) {
    u128 s[16], Mk = 1, ik = 0;                       /* jump of 16 steps: s -> Mk s + ik */
    for (int i = 0; i < 16; i++) { st = st * MULT + inc; s[i] = st; ik = ik * MULT + inc; Mk *= MULT; }
#if defined(__AVX512DQ__) && defined(__AVX512F__)
    uint64_t a[16], b[16];
    for (int i = 0; i < 16; i++) { a[i] = (uint64_t)s[i]; b[i] = (uint64_t)(s[i] >> 64); }
    __m512i lo[2] = {_mm512_loadu_si512(a), _mm512_loadu_si512(a + 8)}, hi[2] = {_mm512_loadu_si512(b), _mm512_loadu_si512(b + 8)};
    const __m512i ml = _mm512_set1_epi64((long long)(uint64_t)Mk), mh = _mm512_set1_epi64((long long)(uint64_t)(Mk >> 64));
    const __m512i il = _mm512_set1_epi64((long long)(uint64_t)ik), ih = _mm512_set1_epi64((long long)(uint64_t)(ik >> 64));
    const __m512i ml1 = _mm512_srli_epi64(ml, 32), m32 = _mm512_set1_epi64(0xffffffffLL);
    for (int64_t k = 0;;) {
        for (int g = 0; g < 2; g++)
            _mm512_storeu_si512(w + k + 8 * g, _mm512_rorv_epi64(_mm512_xor_si512(hi[g], lo[g]), _mm512_srli_epi64(hi[g], 58)));
        k += 16;
        if (k >= q) break;
        for (int g = 0; g < 2; g++) {
            __m512i l = lo[g], l1 = _mm512_srli_epi64(l, 32);
            __m512i p00 = _mm512_mul_epu32(l, ml), p01 = _mm512_mul_epu32(l, ml1), p10 = _mm512_mul_epu32(l1, ml), p11 = _mm512_mul_epu32(l1, ml1);
            __m512i mid = _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(p00, 32), _mm512_and_si512(p01, m32)), _mm512_and_si512(p10, m32));
            __m512i h = _mm512_add_epi64(_mm512_add_epi64(p11, _mm512_srli_epi64(p01, 32)), _mm512_add_epi64(_mm512_srli_epi64(p10, 32), _mm512_srli_epi64(mid, 32)));
            __m512i nl = _mm512_or_si512(_mm512_slli_epi64(mid, 32), _mm512_and_si512(p00, m32));
            h = _mm512_add_epi64(h, _mm512_add_epi64(_mm512_mullo_epi64(hi[g], ml), _mm512_mullo_epi64(l, mh)));
            __m512i r = _mm512_add_epi64(nl, il);
            h = _mm512_add_epi64(h, ih);
            hi[g] = _mm512_mask_add_epi64(h, _mm512_cmplt_epu64_mask(r, nl), h, _mm512_set1_epi64(1));
            lo[g] = r;
        }
    }
    _mm512_storeu_si512(a, lo[1]);
    _mm512_storeu_si512(b, hi[1]);
    return ((u128)b[7] << 64) | a[7];
#else
    for (int64_t k = 0;;) {
        for (int i = 0; i < 16; i++) w[k + i] = out64(s[i]);
        k += 16;
        if (k >= q) break;
        for (int i = 0; i < 16; i++) s[i] = s[i] * Mk + ik;
    }
    return s[15];
#endif
}

/* L uniform float32 numbers in [0, 1) from the NumPy stream; w is work space */
static u128 fill_floats(u128 st, u128 inc, int *has, uint32_t *buf, int64_t L, float *u, uint64_t *w) {
    int64_t k = 0;
    if (*has && L > 0) { u[k++] = (float)(*buf >> 8) * (1.0f / 16777216.0f); *has = 0; }
    int64_t q = (L - k) / 32 * 32;
    if (q > 0) {
        st = pcg_fill(st, inc, q / 2, w);
        const uint32_t *w32 = (const uint32_t *)w;
        for (int64_t i = 0; i < q; i++) u[k + i] = (float)(int32_t)(w32[i] >> 8) * (1.0f / 16777216.0f);
        k += q;
        *buf = w32[q - 1];
    }
    for (; k < L; k += 2) {
        st = st * MULT + inc;
        uint64_t v = out64(st);
        u[k] = (float)((uint32_t)v >> 8) * (1.0f / 16777216.0f);
        uint32_t h = (uint32_t)(v >> 32);
        if (k + 1 < L) u[k + 1] = (float)(h >> 8) * (1.0f / 16777216.0f);
        else *has = 1;
        *buf = h;
    }
    return st;
}

/* batched TA update, see ClauseBank.feedback. C holds the states minus 1 (256 states in one byte), I the include masks as
 * bits and len the number of included literals. rng = {state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger} */
int feedback(uint8_t *C, uint64_t *I, int32_t *len, int64_t n, int64_t o, int64_t W, float s, const uint8_t *X,
             const int64_t *idx, int64_t B, const float *c, const float *SI, const float *SII, uint64_t *rng) {
    if (B > 255 || o > 8192) return 1;
    const int N = 128;
    u128 st = ((u128)rng[0] << 64) | rng[1], inc = ((u128)rng[2] << 64) | rng[3];
    int has = (int)rng[4];
    uint32_t buf = (uint32_t)rng[5];
    float u[16384];
    uint64_t w[8200];
    uint8_t p1[8192], p2[8192];
    uint8_t F[16][256];
    for (int64_t j = 0; j < n; j++) {
        int m = 0, nA = 0, nS = 0;
        if (j % 16 == 0)                             /* selections of the next 16 clauses, one row per clause */
            for (int64_t b = 0; b < B; b++)
                for (int64_t i = 0; i < 16 && j + i < n; i++) {
                    int64_t e = b * n + j + i;
                    F[i][b] = (uint8_t)((SI[e] != 0.0f) | (SII[e] != 0.0f) << 1 | (c[e] != 0.0f) << 2);
                }
        const uint8_t *fl = F[j % 16];
        memset(p1, 0, (size_t)o);
        memset(p2, 0, (size_t)o);
        for (int64_t b = 0; b < B; b++) {
            const uint8_t *x = X + idx[b] * o;
            int a = fl[b] & 1, z = fl[b] >> 1 & 1, f = fl[b] >> 2;
            m += a;
            if (a && f) { nA++; for (int64_t i = 0; i < o; i++) p1[i] += x[i]; }
            if (z && f) { nS++; for (int64_t i = 0; i < o; i++) p2[i] += x[i]; }
        }
        int64_t k = 0, L = 2 * o;
        if (has && L > 0) { u[k++] = (float)(buf >> 8) * (1.0f / 16777216.0f); has = 0; }
        int64_t q = (L - k) / 32 * 32;               /* blocks of 16 generator steps */
        if (q > 0) {
            st = pcg_fill(st, inc, q / 2, w + (k >> 1));
            k += q;
            const uint32_t *w32 = (const uint32_t *)w; /* little endian: low half first, as in NumPy */
            int64_t k0 = k - q;
            for (int64_t i = 0; i < q; i++) u[k0 + i] = (float)(int32_t)(w32[(k0 & ~1LL) + i] >> 8) * (1.0f / 16777216.0f);
            buf = w32[(k0 & ~1LL) + q - 1];
        }
        for (; k < L; k += 2) {
            st = st * MULT + inc;
            uint64_t v = out64(st);
            u[k] = (float)((uint32_t)v >> 8) * (1.0f / 16777216.0f);
            uint32_t h = (uint32_t)(v >> 32);
            if (k + 1 < L) u[k + 1] = (float)(h >> 8) * (1.0f / 16777216.0f);
            else { has = 1; }
            buf = h;
        }
        uint8_t *r = C + j * L, inc[16384 + 64];
        int32_t cnt = 0;
        for (int half = 0; half < 2; half++) {
            const float *uh = u + half * o;
            uint8_t *restrict rh = r + half * o, *restrict ih = inc + half * o;
            for (int64_t i = 0; i < o; i++) {
                int up = half ? nA - p1[i] : p1[i];
                int d2 = half ? p2[i] : nS - p2[i];
                int dec = (int)((float)(m - up) / s + uh[i]);      /* floor, the argument is never negative */
                int t = rh[i] + 1;
                t = t + up - dec + (t <= N ? d2 : 0);
                t = t < 1 ? 1 : t;
                t = t > 2 * N ? 2 * N : t;
                rh[i] = (uint8_t)(t - 1);
                ih[i] = t > N;
            }
        }
        for (int64_t k = L; k < 64 * W; k++) inc[k] = 0;
        for (int64_t k = 0; k < W; k++) {
            uint64_t v = 0;
#ifdef __AVX512BW__
            __m512i z = _mm512_loadu_si512(inc + 64 * k);
            v = _mm512_test_epi8_mask(z, z);
#else
            for (int i = 0; i < 64; i++) v |= (uint64_t)inc[64 * k + i] << i;
#endif
            I[j * W + k] = v;
            cnt += __builtin_popcountll(v);
        }
        len[j] = cnt;
    }
    rng[0] = (uint64_t)(st >> 64); rng[1] = (uint64_t)st; rng[4] = (uint64_t)has; rng[5] = buf;
    return 0;
}

/* as feedback(), for numbers of requests above 1 in SI and SII (update of all classes, study A12) */
int feedback_counts(uint8_t *C, uint64_t *I, int32_t *len, int64_t n, int64_t o, int64_t W, float s, const uint8_t *X,
                    const int64_t *idx, int64_t B, const float *c, const float *SI, const float *SII, uint64_t *rng) {
    if (o > 8192) return 1;
    const int N = 128;
    u128 st = ((u128)rng[0] << 64) | rng[1], inc = ((u128)rng[2] << 64) | rng[3];
    int has = (int)rng[4];
    uint32_t buf = (uint32_t)rng[5];
    float u[16384];
    uint64_t w[8200];
    int32_t p1[8192], p2[8192];
    for (int64_t j = 0; j < n; j++) {
        int32_t m = 0, nA = 0, nS = 0, cnt = 0;
        memset(p1, 0, (size_t)o * 4);
        memset(p2, 0, (size_t)o * 4);
        for (int64_t b = 0; b < B; b++) {
            const uint8_t *x = X + idx[b] * o;
            int32_t a = (int32_t)SI[b * n + j], z = (int32_t)SII[b * n + j];
            m += a;
            if (c[b * n + j] == 0.0f) continue;
            if (a) { nA += a; for (int64_t i = 0; i < o; i++) p1[i] += a * x[i]; }
            if (z) { nS += z; for (int64_t i = 0; i < o; i++) p2[i] += z * x[i]; }
        }
        st = fill_floats(st, inc, &has, &buf, 2 * o, u, w);
        uint8_t *r = C + j * 2 * o, incl[16384 + 64];
        for (int half = 0; half < 2; half++) {
            const float *uh = u + half * o;
            uint8_t *restrict rh = r + half * o, *restrict ih = incl + half * o;
            for (int64_t i = 0; i < o; i++) {
                int32_t up = half ? nA - p1[i] : p1[i];
                int32_t d2 = half ? p2[i] : nS - p2[i];
                int32_t dec = (int32_t)((float)(m - up) / s + uh[i]);
                int32_t t = rh[i] + 1;
                t = t + up - dec + (t <= N ? d2 : 0);
                t = t < 1 ? 1 : t;
                t = t > 2 * N ? 2 * N : t;
                rh[i] = (uint8_t)(t - 1);
                ih[i] = t > N;
            }
        }
        for (int64_t k = 2 * o; k < 64 * W; k++) incl[k] = 0;
        for (int64_t k = 0; k < W; k++) {
            uint64_t v = 0;
            for (int i = 0; i < 64; i++) v |= (uint64_t)incl[64 * k + i] << i;
            I[j * W + k] = v;
            cnt += __builtin_popcountll(v);
        }
        len[j] = cnt;
    }
    rng[0] = (uint64_t)(st >> 64); rng[1] = (uint64_t)st; rng[4] = (uint64_t)has; rng[5] = buf;
    return 0;
}

/* all_class_update() of ggth/tm.py. d1, d2: (B, m) probabilities of Type I and Type II requests in float32. work holds
 * 2 m n + 2 n bytes. Signs, counts and weight changes are kept in bytes, so that they stay in the L2 cache. */
int all_classes(const float *Wt, int64_t m, int64_t n, const float *c, const int64_t *y, int64_t B, const float *d1,
                const float *d2, float *SI, float *SII, float *dW, uint64_t *rng, uint8_t *work) {
    if (n > 16384 || m > 255 || B > 127) return 1;
    u128 st = ((u128)rng[0] << 64) | rng[1], inc = ((u128)rng[2] << 64) | rng[3];
    int has = (int)rng[4];
    uint32_t buf = (uint32_t)rng[5];
    float u[16384];
    uint64_t w[8200];
    uint8_t cb[16384];
    uint8_t *pos = work, *a = work + 2 * m * n, *z = a + n;
    int8_t *dk8 = (int8_t *)(work + m * n);
    for (int64_t i = 0; i < m * n; i++) pos[i] = Wt[i] >= 0;
    memset(dk8, 0, (size_t)(m * n));
    for (int64_t b = 0; b < B; b++) {
        for (int64_t j = 0; j < n; j++) cb[j] = c[b * n + j] != 0.0f;
        memset(a, 0, (size_t)(2 * n));
        for (int64_t k = 0; k < m; k++) {
            st = fill_floats(st, inc, &has, &buf, n, u, w);
            const uint8_t own = k == y[b];
            const float p1 = d1[b * m + k], p2 = d2[b * m + k];
            const uint8_t *restrict wk = pos + k * n;
            int8_t *restrict dk = dk8 + k * n;
            uint8_t *restrict a_ = a, *restrict z_ = z;
            const uint8_t *restrict c_ = cb;
            const int8_t sg = own ? 1 : -1;
            for (int64_t j = 0; j < n; j++) {
                const uint8_t one = wk[j] == own;
                const uint8_t r1 = one & (uint8_t)(u[j] <= p1), r2 = (uint8_t)(one ^ 1) & (uint8_t)(u[j] <= p2);
                a_[j] += r1;
                z_[j] += r2;
                dk[j] += (int8_t)(sg * (int8_t)((r1 | r2) & c_[j]));
            }
        }
        for (int64_t j = 0; j < n; j++) { SI[b * n + j] = a[j]; SII[b * n + j] = z[j]; }
    }
    for (int64_t i = 0; i < m * n; i++) dW[i] = dk8[i];
    rng[0] = (uint64_t)(st >> 64); rng[1] = (uint64_t)st; rng[4] = (uint64_t)has; rng[5] = buf;
    return 0;
}

/* one Adam step on n float32 parameters, the operations of Adam.step in ggth/tm.py in the same order, without temporaries.
 * k = {b1, 1 - b1, b2, 1 - b2, 1 - b1^t, 1 - b2^t, lr, eps} */
void adam(float *restrict p, float *restrict m, float *restrict v, const float *restrict g, int64_t n, const float *k) {
    const float b1 = k[0], a1 = k[1], b2 = k[2], a2 = k[3], c1 = k[4], c2 = k[5], lr = k[6], eps = k[7];
    for (int64_t i = 0; i < n; i++) {
        m[i] = b1 * m[i] + a1 * g[i];
        v[i] = b2 * v[i] + (a2 * g[i]) * g[i];
        p[i] -= (lr * (m[i] / c1)) / (__builtin_sqrtf(v[i] / c2) + eps);
    }
}

void absolute(const float *restrict x, float *restrict y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = __builtin_fabsf(x[i]);
}

/* sign(x) where |x| > d, else 0; y holds |x| on entry */
void ternary(const float *restrict x, float *restrict y, int64_t n, float d) {
    for (int64_t i = 0; i < n; i++) {
        float s = x[i] > 0 ? 1.0f : -1.0f;
        y[i] = y[i] > d ? s : 0.0f;
    }
}

/* ---- clauses trained by gradients (ggth/gradclause.py, study A17) */

/* include masks of the latent weights, literal i is included if w > 0.5 */
void gc_mask(const float *w, int64_t n, int64_t L, int64_t W, uint64_t *I, int32_t *len) {
    for (int64_t j = 0; j < n; j++) {
        const float *r = w + j * L;
        int32_t cnt = 0;
        for (int64_t k = 0; k < W; k++) {
            uint64_t v = 0;
            int64_t hi = L - 64 * k < 64 ? L - 64 * k : 64;
#ifdef __AVX512F__
            if (hi == 64) {
                const __m512 t = _mm512_set1_ps(0.5f);
                for (int g = 0; g < 4; g++) v |= (uint64_t)_mm512_cmp_ps_mask(_mm512_loadu_ps(r + 64 * k + 16 * g), t, _CMP_GT_OQ) << (16 * g);
            } else
#endif
            for (int64_t i = 0; i < hi; i++) v |= (uint64_t)(r[64 * k + i] > 0.5f) << i;
            I[j * W + k] = v;
            cnt += __builtin_popcountll(v);
        }
        len[j] = cnt;
    }
}

/* -log(1 - w) for w in [0, 0.999], single precision, without a library call so that the loop is vectorized */
static inline float neg_log1m(float w) {
    float x = 1.0f - w;
    union { float f; int32_t i; } u = {x};
    int32_t e = (u.i - 0x3f3504f3) >> 23;                 /* x = 2^e m with m in [sqrt(1/2), sqrt(2)) */
    u.i -= e << 23;
    float f = u.f - 1.0f, s = f / (2.0f + f), z = s * s;
    float p = z * (0.6666667f + z * (0.4f + z * (0.2857143f + z * 0.2222222f)));
    float l = 2.0f * s + s * p;                          /* log(m) = 2 (s + s^3/3 + s^5/5 + ...) */
    return -((float)e * 0.6931472f + l);
}

/* activation functions and their derivatives, see activation() in ggth/gradclause.py */
void gc_act(const float *restrict w, float *restrict h, float *restrict dh, int64_t n, int nlaf, double alpha) {
    if (!nlaf) {
        for (int64_t i = 0; i < n; i++) { h[i] = neg_log1m(w[i]); dh[i] = 1.0f / (1.0f - w[i]); }
        return;
    }
    double a2 = alpha * alpha, a4 = a2 * a2, a8 = a4 * a4;
    const float al = (float)alpha, K = (float)(a8 / (1.0 - a8)), K8 = (float)(8.0 * alpha * a8 / (1.0 - a8));
    for (int64_t i = 0; i < n; i++) {
        float x = al * w[i], x2 = x * x, x4 = x2 * x2, a = x4 * x4, q = 1.0f / (1.0f - a);
        h[i] = K * a * q;
        dh[i] = K8 * (x4 * x2 * x) * q * q;
    }
}

/* sums of h over the false literals of a sample, bits p; L is rounded up to blocks of 16 with zero padding in h */
static inline float masked_sum(const float *h, const uint64_t *p, int64_t L16) {
#ifdef __AVX512F__
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t k = 0;
    const uint16_t *q = (const uint16_t *)p;
    for (; k + 4 <= L16; k += 4) {
        s0 = _mm512_mask_add_ps(s0, q[k], s0, _mm512_loadu_ps(h + 16 * k));
        s1 = _mm512_mask_add_ps(s1, q[k + 1], s1, _mm512_loadu_ps(h + 16 * k + 16));
        s2 = _mm512_mask_add_ps(s2, q[k + 2], s2, _mm512_loadu_ps(h + 16 * k + 32));
        s3 = _mm512_mask_add_ps(s3, q[k + 3], s3, _mm512_loadu_ps(h + 16 * k + 48));
    }
    for (; k < L16; k++) s0 = _mm512_mask_add_ps(s0, q[k], s0, _mm512_loadu_ps(h + 16 * k));
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#else
    double s = 0;
    for (int64_t i = 0; i < 16 * L16; i++) if (p[i >> 6] >> (i & 63) & 1) s += h[i];
    return (float)s;
#endif
}

/* y_i = sum_b a_b [literal i false in sample b] */
static inline void masked_acc(float *y, const float *a, const uint64_t *const *P, int64_t B, int64_t L16) {
#ifdef __AVX512F__
    for (int64_t k = 0; k < L16; k++) {
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        int64_t b = 0;
        for (; b + 4 <= B; b += 4) {
            s0 = _mm512_mask_add_ps(s0, ((const uint16_t *)P[b])[k], s0, _mm512_set1_ps(a[b]));
            s1 = _mm512_mask_add_ps(s1, ((const uint16_t *)P[b + 1])[k], s1, _mm512_set1_ps(a[b + 1]));
            s2 = _mm512_mask_add_ps(s2, ((const uint16_t *)P[b + 2])[k], s2, _mm512_set1_ps(a[b + 2]));
            s3 = _mm512_mask_add_ps(s3, ((const uint16_t *)P[b + 3])[k], s3, _mm512_set1_ps(a[b + 3]));
        }
        for (; b < B; b++) s0 = _mm512_mask_add_ps(s0, ((const uint16_t *)P[b])[k], s0, _mm512_set1_ps(a[b]));
        _mm512_storeu_ps(y + 16 * k, _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    }
#else
    for (int64_t i = 0; i < 16 * L16; i++) y[i] = 0;
    for (int64_t b = 0; b < B; b++)
        for (int64_t i = 0; i < 16 * L16; i++) if (P[b][i >> 6] >> (i & 63) & 1) y[i] += a[b];
#endif
}

/* one training step of GradClauseBank, clause by clause: gradient, Adam and clipping. kind: 0 log, 1 nlaf, 2 ste.
 * P: packed false literals of the split, dc = dL/dc (B, n), k: constants of adam(), cap: largest latent weight */
int gc_step(float *w, float *m, float *v, int64_t n, int64_t L, int64_t W, const uint64_t *P, const int64_t *idx, int64_t B,
            const float *dc, const uint64_t *I, int kind, double alpha, float cap, const float *k) {
    if (B > 1024 || L > 16384) return 1;
    float h[16384 + 64], dh[16384 + 64], g[16384 + 64], a[1024];
    const uint64_t *R[1024];
    const int64_t L16 = (L + 15) / 16;
    for (int64_t b = 0; b < B; b++) R[b] = P + idx[b] * W;
    for (int64_t j = 0; j < n; j++) {
        float *wj = w + j * L;
        if (kind < 2) {
            gc_act(wj, h, dh, L, kind, alpha);
            for (int64_t i = L; i < 16 * L16; i++) h[i] = 0;
            for (int64_t b = 0; b < B; b++) {
                float s = 1.0f / (1.0f + masked_sum(h, R[b], L16));
                a[b] = -dc[b * n + j] * s * s;
            }
            masked_acc(g, a, R, B, L16);
            for (int64_t i = 0; i < L; i++) g[i] *= dh[i];
        } else {
            int64_t one[1024];
            for (int64_t b = 0; b < B; b++) {
                int cnt = 0;
                one[b] = -1;
                for (int64_t q = 0; q < W && cnt < 2; q++) {
                    uint64_t x = R[b][q] & I[j * W + q];
                    if (x) { cnt += __builtin_popcountll(x); one[b] = 64 * q + __builtin_ctzll(x); }
                }
                a[b] = cnt == 0 ? -dc[b * n + j] : 0.0f;
                if (cnt != 1) one[b] = -1;
            }
            masked_acc(g, a, R, B, L16);
            for (int64_t b = 0; b < B; b++) if (one[b] >= 0) g[one[b]] -= dc[b * n + j];
        }
        adam(wj, m + j * L, v + j * L, g, L, k);
        for (int64_t i = 0; i < L; i++) { float x = wj[i] < 0 ? 0 : wj[i]; wj[i] = x > cap ? cap : x; }
    }
    return 0;
}
