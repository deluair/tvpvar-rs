#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 12, H = 40, P = 2, K = 1 + N * P };
typedef struct { double b[K][N], a[N][N]; } Input;
typedef struct { double irf[H][N][N], fevd[H][N][N]; } Output;

static void compute(const Input *in, Output *out) {
    memcpy(out->irf[0], in->a, sizeof in->a);
    for (int h = 1; h < H; ++h) {
        memset(out->irf[h], 0, sizeof out->irf[h]);
        for (int l = 1; l <= P && l <= h; ++l)
            for (int j = 0; j < N; ++j)
                for (int k = 0; k < N; ++k)
                    for (int i = 0; i < N; ++i)
                        out->irf[h][j][i] += in->b[1+(l-1)*N+k][i] * out->irf[h-l][j][k];
    }
    for (int h = 0; h < H; ++h)
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                double x = out->irf[h][j][i];
                out->fevd[h][j][i] = x*x + (h ? out->fevd[h-1][j][i] : 0.);
            }
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < N; ++i) {
            double s = 0;
            for (int j = 0; j < N; ++j) s += out->fevd[h][j][i];
            for (int j = 0; j < N; ++j) out->fevd[h][j][i] /= s;
        }
}

static long long ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int count = atoi(argv[1]);
    if (count <= 0) return 1;
    Input *in = calloc(count, sizeof(Input));
    Output *out = calloc(count, sizeof(Output));
    if (!in || !out || fread(in, sizeof(Input), count, stdin) != (size_t)count) return 1;
    for (int r = 0; r < 11; ++r) {
        long long start = ns();
        for (int i = 0; i < count; ++i) compute(in+i, out+i);
        __asm__ volatile("" : : "r"(out) : "memory");
        long long elapsed = ns() - start;
        if (r >= 2) fprintf(stderr, "%lld\n", elapsed);
    }
    int ok = fwrite(out, sizeof(Output), count, stdout) == (size_t)count;
    free(in);
    free(out);
    return !ok;
}
