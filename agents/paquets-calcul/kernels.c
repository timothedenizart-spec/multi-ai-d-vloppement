/* Noyaux de calcul déterministes pour pulse-essaim.
 * Compilé avec: gcc -O3 -march=native -fopenmp -shared -fPIC kernels.c -o libkernels.so -lm
 * Les opérations par unité sont indépendantes de la taille du paquet.
 * Le tampon de descripteurs (512 float32 = 2048 octets par neurone) est
 * réellement matérialisé en RAM pour que le pic RSS mesure le paquet.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

#define D 512
#define REC_BYTES 99
#define REC_BODY 54

static int inited = 0;
static float pat[8][D];
static float qpat[8][D];
static float wvec[D];
static float gamma_[D];
static float beta_[D];
static float bias_;

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float u01_to_pm1(uint64_t x) {
    return ((float)(x >> 40) * (1.0f / 16777216.0f) - 0.5f) * 2.0f;
}

static uint64_t fnv1a64(const uint8_t *data, size_t n, uint64_t seed) {
    uint64_t h = 1469598103934665603ULL ^ seed;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int mul_size(uint64_t a, uint64_t b, size_t *out) {
    if (a != 0 && b > (uint64_t)(SIZE_MAX / a)) return 0;
    *out = (size_t)(a * b);
    return 1;
}

void pe_init(void) {
    if (inited) return;
    uint64_t s = 0x123456789abcdef0ULL;
    for (int p = 0; p < 8; p++)
        for (int k = 0; k < D; k++)
            pat[p][k] = u01_to_pm1(splitmix64(&s));
    for (int p = 0; p < 8; p++)
        for (int k = 0; k < D; k++)
            qpat[p][k] = u01_to_pm1(splitmix64(&s));
    for (int k = 0; k < D; k++) wvec[k] = u01_to_pm1(splitmix64(&s));
    for (int k = 0; k < D; k++) gamma_[k] = 0.5f + u01_to_pm1(splitmix64(&s)) * 0.5f;
    for (int k = 0; k < D; k++) beta_[k] = u01_to_pm1(splitmix64(&s)) * 0.25f;
    bias_ = u01_to_pm1(splitmix64(&s)) * 0.5f;
    inited = 1;
}

void pe_set_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
}

int pe_threads(void) {
    return omp_get_max_threads();
}

void pe_free(void *p) { free(p); }

/* ---------- 1. Calcul des couches: 350 x 4096 neurones, descripteur 512-d ---------- */
int pe_layers_run(uint64_t start, uint64_t stop, float **out_ptr, uint64_t *out_n) {
    pe_init();
    if (stop < start) return -2;
    uint64_t n = stop - start;
    *out_n = n;
    if (n == 0) { *out_ptr = NULL; return 0; }
    size_t nx, no;
    if (!mul_size(n, (uint64_t)D * sizeof(float), &nx)) return -2;
    if (!mul_size(n, sizeof(float), &no)) return -2;
    float *x = (float *)malloc(nx);
    if (!x) return -1;
    float *out = (float *)malloc(no);
    if (!out) { free(x); return -1; }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint64_t gid = start + u;
        memcpy(x + u * D, pat[gid & 7], (size_t)D * sizeof(float));
    }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        const float *xi = x + u * D;
        double acc = 0.0;
        for (int k = 0; k < D; k++) acc += (double)xi[k] * (double)wvec[k];
        double v = acc + (double)bias_;
        out[u] = (float)(v > 0.0 ? v : 0.0);
    }
    free(x);
    *out_ptr = out;
    return 0;
}

/* ---------- 2. Normalisation (moyenne/variance + gamma/beta, 1024 params) ---------- */
int pe_norm_run(uint64_t start, uint64_t stop, float **out_ptr, uint64_t *out_n) {
    pe_init();
    if (stop < start) return -2;
    uint64_t n = stop - start;
    *out_n = n;
    if (n == 0) { *out_ptr = NULL; return 0; }
    size_t nx;
    if (!mul_size(n, (uint64_t)D * sizeof(float), &nx)) return -2;
    float *x = (float *)malloc(nx);
    if (!x) return -1;
    float *y = (float *)malloc(nx);
    if (!y) { free(x); return -1; }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint64_t gid = start + u;
        memcpy(x + u * D, pat[gid & 7], (size_t)D * sizeof(float));
    }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        const float *xi = x + u * D;
        float *yi = y + u * D;
        double mean = 0.0;
        for (int k = 0; k < D; k++) mean += (double)xi[k];
        mean /= (double)D;
        double var = 0.0;
        for (int k = 0; k < D; k++) {
            double d = (double)xi[k] - mean;
            var += d * d;
        }
        var /= (double)D;
        double inv = 1.0 / sqrt(var + 1e-5);
        for (int k = 0; k < D; k++) {
            double v = ((double)xi[k] - mean) * inv * (double)gamma_[k] + (double)beta_[k];
            yi[k] = (float)v;
        }
    }
    free(x);
    *out_ptr = y;
    return 0;
}

/* ---------- 3. Mise à jour des poids (605 538 paramètres à l'échelle 1x) ---------- */
int pe_update_run(uint64_t start, uint64_t stop, float lr, float wd, float **out_ptr, uint64_t *out_n) {
    pe_init();
    if (stop < start) return -2;
    uint64_t n = stop - start;
    *out_n = n;
    if (n == 0) { *out_ptr = NULL; return 0; }
    size_t no;
    if (!mul_size(n, sizeof(float), &no)) return -2;
    float *out = (float *)malloc(no);
    if (!out) return -1;
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint64_t gid = start + u;
        uint64_t s1 = 0x51ed270b1c9e5a31ULL ^ (gid * 0x9e3779b97f4a7c15ULL);
        uint64_t s2 = 0xa24baed4963ee407ULL ^ (gid * 0xbf58476d1ce4e5b9ULL);
        double w = (double)u01_to_pm1(splitmix64(&s1));
        double target = (double)u01_to_pm1(splitmix64(&s2));
        double grad = (w - target) + (double)wd * w;
        double nw = w - (double)lr * grad;
        out[u] = (float)nw;
    }
    *out_ptr = out;
    return 0;
}

/* ---------- 4/5. Sélection top-k (proximité 25 % ou réseau 50 voisins) ---------- */
typedef struct { float score; uint32_t idx; } cand_t;

static int cand_cmp(const void *a, const void *b) {
    const cand_t *ca = (const cand_t *)a;
    const cand_t *cb = (const cand_t *)b;
    if (ca->score > cb->score) return -1;
    if (ca->score < cb->score) return 1;
    if (ca->idx < cb->idx) return -1;
    if (ca->idx > cb->idx) return 1;
    return 0;
}

int pe_select_run(uint64_t start_query, uint64_t n_queries, uint32_t candidates, uint32_t topk,
                  int mode, int32_t **out_ptr, uint64_t *out_n) {
    pe_init();
    if (n_queries == 0) { *out_ptr = NULL; *out_n = 0; return 0; }
    if (candidates == 0 || topk == 0 || topk > candidates) return -2;
    if (n_queries > (uint64_t)UINT32_MAX) return -2;
    uint64_t total_neurons;
    if (n_queries > (uint64_t)UINT64_MAX / candidates) return -2;
    total_neurons = n_queries * (uint64_t)candidates;
    size_t nx;
    if (!mul_size(total_neurons, (uint64_t)D * sizeof(float), &nx)) return -2;
    size_t no;
    if (!mul_size(n_queries, (uint64_t)topk * sizeof(int32_t), &no)) return -2;
    float *x = (float *)malloc(nx);
    if (!x) return -1;
    int32_t *out = (int32_t *)malloc(no);
    if (!out) { free(x); return -1; }

    /* Phase 1: matérialise tous les descripteurs du paquet. */
    #pragma omp parallel for schedule(static)
    for (uint64_t q = 0; q < n_queries; q++) {
        uint64_t qg = start_query + q;
        float *base = x + q * (uint64_t)candidates * D;
        for (uint32_t c = 0; c < candidates; c++) {
            uint64_t gid = qg * (uint64_t)candidates + c;
            memcpy(base + (size_t)c * D, pat[gid & 7], (size_t)D * sizeof(float));
        }
    }

    /* Phase 2: scores et top-k déterministes (égalité -> plus petit indice). */
    int alloc_failed = 0;
    #pragma omp parallel
    {
        cand_t *arr = (cand_t *)malloc((size_t)candidates * sizeof(cand_t));
        if (!arr) {
            #pragma omp atomic write
            alloc_failed = 1;
        } else {
            #pragma omp for schedule(static)
            for (uint64_t q = 0; q < n_queries; q++) {
                uint64_t qg = start_query + q;
                const float *query = qpat[qg & 7];
                const float *base = x + q * (uint64_t)candidates * D;
                for (uint32_t c = 0; c < candidates; c++) {
                    const float *xi = base + (size_t)c * D;
                    double score = 0.0;
                    if (mode == 0) {
                        for (int k = 0; k < D; k++) score += (double)xi[k] * (double)query[k];
                    } else {
                        double dist = 0.0;
                        for (int k = 0; k < D; k++) {
                            double d = (double)xi[k] - (double)query[k];
                            dist += d * d;
                        }
                        score = -dist;
                    }
                    arr[c].score = (float)score;
                    arr[c].idx = c;
                }
                qsort(arr, candidates, sizeof(cand_t), cand_cmp);
                int32_t *qo = out + q * (uint64_t)topk;
                for (uint32_t k = 0; k < topk; k++) qo[k] = (int32_t)arr[k].idx;
            }
            free(arr);
        }
    }
    free(x);
    if (alloc_failed) { free(out); return -1; }
    *out_ptr = out;
    *out_n = (uint64_t)n_queries * topk;
    return 0;
}

/* ---------- 6/7/8. Spécialistes compacts 99 octets + clé de reconnaissance ---------- */
static void fill_body(uint64_t gid, const float *xi, uint8_t rec[REC_BYTES]) {
    uint16_t layer = (uint16_t)((gid >> 17) & 0xFFFFu);
    uint16_t group = (uint16_t)((gid >> 14) & 7u);
    uint16_t slot = (uint16_t)(gid & 16383u);
    memcpy(rec + 0, &layer, 2);
    memcpy(rec + 2, &group, 2);
    memcpy(rec + 4, &slot, 2);
    int32_t wq[8];
    for (int i = 0; i < 8; i++) wq[i] = (int32_t)(xi[i] * 100000.0f);
    memcpy(rec + 6, wq, 32);
    float sc[4];
    for (int s = 0; s < 4; s++) {
        double a = 0.0;
        const float *seg = xi + s * 128;
        for (int k = 0; k < 128; k++) a += (double)seg[k];
        sc[s] = (float)(a / 128.0);
    }
    memcpy(rec + 38, sc, 16);
}

static void add_digest(uint8_t rec[REC_BYTES]) {
    uint64_t h1 = fnv1a64(rec, REC_BODY, 0x0000000000000000ULL);
    uint64_t h2 = fnv1a64(rec, REC_BODY, 0x9e3779b97f4a7c15ULL);
    memcpy(rec + 54, &h1, 8);
    memcpy(rec + 62, &h2, 8);
    memset(rec + 70, 0, REC_BYTES - 70);
}

int pe_specialists_run(uint64_t start, uint64_t stop, uint8_t **out_ptr, uint64_t *out_n) {
    pe_init();
    if (stop < start) return -2;
    uint64_t n = stop - start;
    *out_n = n;
    if (n == 0) { *out_ptr = NULL; return 0; }
    size_t nx, no;
    if (!mul_size(n, (uint64_t)D * sizeof(float), &nx)) return -2;
    if (!mul_size(n, (uint64_t)REC_BYTES, &no)) return -2;
    float *x = (float *)malloc(nx);
    if (!x) return -1;
    uint8_t *out = (uint8_t *)malloc(no);
    if (!out) { free(x); return -1; }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint64_t gid = start + u;
        memcpy(x + u * D, pat[gid & 7], (size_t)D * sizeof(float));
    }
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint8_t *rec = out + u * REC_BYTES;
        fill_body(start + u, x + u * D, rec);
        add_digest(rec);
    }
    free(x);
    *out_ptr = out;
    return 0;
}

/* Clé de reconnaissance imposée par le cahier des charges. */
static const char TRUE_KEY[] = "A7§1§12§";
static const uint16_t KEY_LAYER = 7;
static const uint16_t KEY_GROUP = 1;
static const uint16_t KEY_SLOT = 12;

static void target_body(uint8_t rec[REC_BYTES]) {
    /* Corps déterministe de l'enregistrement cible (layer=7, group=1, slot=12). */
    uint16_t layer = KEY_LAYER, group = KEY_GROUP, slot = KEY_SLOT;
    memcpy(rec + 0, &layer, 2);
    memcpy(rec + 2, &group, 2);
    memcpy(rec + 4, &slot, 2);
    float xi[D];
    memcpy(xi, pat[((KEY_LAYER << 17) | (KEY_GROUP << 14) | KEY_SLOT) & 7], (size_t)D * sizeof(float));
    int32_t wq[8];
    for (int i = 0; i < 8; i++) wq[i] = (int32_t)(xi[i] * 100000.0f);
    memcpy(rec + 6, wq, 32);
    float sc[4];
    for (int s = 0; s < 4; s++) {
        double a = 0.0;
        for (int k = 0; k < 128; k++) a += (double)xi[s * 128 + k];
        sc[s] = (float)(a / 128.0);
    }
    memcpy(rec + 38, sc, 16);
    memset(rec + REC_BODY, 0, REC_BYTES - REC_BODY);
}

static uint64_t true_tag(void) {
    uint8_t body[REC_BYTES];
    target_body(body);
    uint8_t keybuf[REC_BODY + 64];
    memcpy(keybuf, body, REC_BODY);
    memcpy(keybuf + REC_BODY, TRUE_KEY, sizeof(TRUE_KEY) - 1);
    return fnv1a64(keybuf, REC_BODY + sizeof(TRUE_KEY) - 1, 0x13198a2e03707344ULL);
}

int pe_key_run(uint64_t start, uint64_t stop, const char *key, uint32_t key_len,
               uint8_t **out_ptr, uint64_t *out_n) {
    pe_init();
    if (stop < start) return -2;
    uint64_t n = stop - start;
    *out_n = n;
    if (n == 0) { *out_ptr = NULL; return 0; }
    if (key_len > 64) return -2;
    size_t no;
    if (!mul_size(n, sizeof(uint8_t), &no)) return -2;
    uint8_t *out = (uint8_t *)malloc(no);
    if (!out) return -1;
    uint64_t tag = true_tag();
    #pragma omp parallel for schedule(static)
    for (uint64_t u = 0; u < n; u++) {
        uint64_t gid = start + u;
        uint16_t layer = (uint16_t)((gid >> 17) & 0xFFFFu);
        uint16_t group = (uint16_t)((gid >> 14) & 7u);
        uint16_t slot = (uint16_t)(gid & 16383u);
        uint8_t match = 0;
        if (layer == KEY_LAYER && group == KEY_GROUP && slot == KEY_SLOT) {
            uint8_t body[REC_BYTES];
            uint8_t buf[REC_BYTES + 64];
            float xi[D];
            memcpy(xi, pat[gid & 7], (size_t)D * sizeof(float));
            fill_body(gid, xi, body);
            memcpy(body + REC_BODY, key, key_len);
            uint64_t h = fnv1a64(body, (size_t)REC_BODY + key_len, 0x13198a2e03707344ULL);
            match = (h == tag) ? 1 : 0;
        }
        out[u] = match;
    }
    *out_ptr = out;
    return 0;
}
