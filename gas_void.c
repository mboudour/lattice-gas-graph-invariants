/* Boolean lattice gases in a closed box, started with a circular void.
 *
 *   gas_void MODEL SIDE PIX FRAMES STEPS DENSITY SEED  > density.raw
 *
 * MODEL 4: HPP, square lattice, head-on pairs scatter.
 * MODEL 6: FHP-I, triangular lattice, head-on pairs and symmetric triples scatter.
 * SIDE is the box side in lattice units; each frame is a PIX x PIX array of
 * bytes, 255 * (mean occupation of a channel in that pixel).
 * Walls reverse every particle that reaches them.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
static int R, C, Q;
static u8 *n[6], *m[6], *rnd;
#define AT(a, r) ((a) + (size_t)(r) * C)

static uint64_t s = 88172645463325252ULL;
static uint64_t xs(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

/* Column shift of direction q for a particle leaving row r; row shift in *dr. */
static int shift(int q, int r, int *dr) {
    static const int r4[4] = {0, -1, 0, 1}, c4[4] = {1, 0, -1, 0};
    static const int r6[6] = {0, -1, -1, 0, 1, 1};
    if (Q == 4) { *dr = r4[q]; return c4[q]; }
    *dr = r6[q];
    int odd = r & 1;
    switch (q) {
        case 0: return 1;
        case 3: return -1;
        case 1: case 5: return odd ? 1 : 0;
        default: return odd ? 0 : -1;
    }
}

static void stream(void) {
    for (int q = 0; q < Q; q++) {
        memset(m[q], 0, (size_t)R * C);
        for (int r = 0; r < R; r++) {
            int dr, dc = shift(q, r, &dr), t = r + dr;
            if (t < 0 || t >= R) continue;
            u8 *src = AT(n[q], r), *dst = AT(m[q], t);
            if (dc == 0) memcpy(dst, src, C);
            else if (dc > 0) memcpy(dst + 1, src, C - 1);
            else memcpy(dst, src + 1, C - 1);
        }
        u8 *x = n[q]; n[q] = m[q]; m[q] = x;
    }
}

static void reverse(int r, int c) {
    for (int q = 0; q < Q / 2; q++) {
        u8 *a = AT(n[q], r) + c, *b = AT(n[q + Q / 2], r) + c, x = *a;
        *a = *b; *b = x;
    }
}

static void collide(void) {
    size_t N = (size_t)R * C;
    for (int r = 1; r < R - 1; r++) {
        u8 *restrict a = AT(n[0], r), *restrict b = AT(n[1], r);
        u8 *restrict c = AT(n[2], r), *restrict d = AT(n[3], r);
        if (Q == 4) {
            for (int k = 1; k < C - 1; k++) {
                u8 h = (a[k] & c[k] & (1 ^ (b[k] | d[k]))) | (b[k] & d[k] & (1 ^ (a[k] | c[k])));
                a[k] ^= h; b[k] ^= h; c[k] ^= h; d[k] ^= h;
            }
        } else {
            u8 *restrict e = AT(n[4], r), *restrict f = AT(n[5], r);
            const u8 *restrict p = rnd + xs() % N;     /* random chirality */
            for (int k = 1; k < C - 1; k++) {
                u8 x = a[k] & d[k] & (1 ^ (b[k] | c[k] | e[k] | f[k]));
                u8 y = b[k] & e[k] & (1 ^ (a[k] | c[k] | d[k] | f[k]));
                u8 z = c[k] & f[k] & (1 ^ (a[k] | b[k] | d[k] | e[k]));
                u8 t = (a[k] ^ b[k]) & (b[k] ^ c[k]) & (c[k] ^ d[k]) & (d[k] ^ e[k]) & (e[k] ^ f[k]);
                u8 g = p[k], h = 1 ^ g;
                u8 A = t | x | (g & z) | (h & y);
                u8 B = t | y | (g & x) | (h & z);
                u8 D = t | z | (g & y) | (h & x);
                a[k] ^= A; d[k] ^= A; b[k] ^= B; e[k] ^= B; c[k] ^= D; f[k] ^= D;
            }
        }
    }
    for (int k = 0; k < C; k++) { reverse(0, k); reverse(R - 1, k); }
    for (int r = 1; r < R - 1; r++) { reverse(r, 0); reverse(r, C - 1); }
}

static long mass(void) {
    long t = 0;
    for (int q = 0; q < Q; q++)
        for (size_t i = 0; i < (size_t)R * C; i++) t += n[q][i];
    return t;
}

int main(int argc, char **argv) {
    if (argc != 8) { fprintf(stderr, "see the header of gas_void.c\n"); return 1; }
    Q = atoi(argv[1]);
    int side = atoi(argv[2]), pix = atoi(argv[3]), frames = atoi(argv[4]), steps = atoi(argv[5]);
    double den = atof(argv[6]), hy = Q == 6 ? sqrt(3) / 2 : 1;
    s ^= (uint64_t)atoi(argv[7]) * 0x9E3779B97F4A7C15ULL;
    C = side; R = (int)(side / hy);
    size_t N = (size_t)R * C;
    for (int q = 0; q < Q; q++) { n[q] = calloc(N, 1); m[q] = calloc(N, 1); }
    rnd = malloc(N + C);
    for (size_t i = 0; i < N + C; i++) rnd[i] = xs() >> 63;
    int *px = malloc(C * 2 * sizeof *px), *py = malloc(R * sizeof *py);
    float *sum = malloc(sizeof(float) * pix * pix), *cnt = calloc(pix * pix, sizeof(float));
    for (int r = 0; r < R; r++) {
        double y = r * hy;
        py[r] = fmin(pix - 1, y * pix / side);
        for (int c = 0; c < C; c++) {
            double x = c + (Q == 6 && (r & 1) ? 0.5 : 0);
            px[(r & 1) * C + c] = fmin(pix - 1, x * pix / side);
            cnt[py[r] * pix + px[(r & 1) * C + c]] += Q;
            double ux = x / side - 0.36, uy = y / side - 0.62;      /* void centre */
            if (ux * ux + uy * uy < 0.13 * 0.13) continue;          /* void radius */
            for (int q = 0; q < Q; q++)
                AT(n[q], r)[c] = (xs() >> 11) * 0x1p-53 < den;
        }
    }
    /* nothing may start on the wall pointing out of the box */
    for (int q = 0; q < Q; q++) {
        memset(AT(n[q], 0), 0, C); memset(AT(n[q], R - 1), 0, C);
        for (int r = 0; r < R; r++) AT(n[q], r)[0] = AT(n[q], r)[C - 1] = 0;
    }
    long m0 = mass();
    u8 *img = malloc(pix * pix);
    for (int f = 0; f < frames; f++) {
        memset(sum, 0, sizeof(float) * pix * pix);
        for (int r = 0; r < R; r++) {
            float *row = sum + py[r] * pix; int *p = px + (r & 1) * C;
            for (int q = 0; q < Q; q++) { u8 *a = AT(n[q], r); for (int c = 0; c < C; c++) row[p[c]] += a[c]; }
        }
        for (int i = 0; i < pix * pix; i++) img[i] = (u8)(255 * sum[i] / cnt[i] + 0.5);
        fwrite(img, 1, pix * pix, stdout);
        for (int k = 0; k < steps; k++) { stream(); collide(); }
    }
    long m1 = mass();
    fprintf(stderr, "model %d: %ld particles at start, %ld at end\n", Q, m0, m1);
    return m0 != m1;
}
