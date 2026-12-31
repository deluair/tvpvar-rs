#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 12, H = 40, P = 2, K = 1 + N * P };
typedef struct { double b[K][N], a[N][N]; } Input;
typedef struct { double irf[H][N][N], fevd[H][N][N]; } Output;

static void compute(const Input *restrict in, Output *restrict out) {
    double squares[N][N] = {0};
    memcpy(out->irf[0], in->a, sizeof in->a);
    for (int h = 0; h < H; ++h) {
        if (h) memset(out->irf[h], 0, sizeof out->irf[h]);
        for (int l = 1; l <= P && l <= h; ++l)
            for (int j = 0; j < N; ++j)
                for (int k = 0; k < N; ++k)
                    for (int i = 0; i < N; ++i)
                        out->irf[h][j][i] += in->b[1+(l-1)*N+k][i] * out->irf[h-l][j][k];
        double total[N] = {0};
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                double x = out->irf[h][j][i];
                squares[j][i] += x*x;
                total[i] += squares[j][i];
            }
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                out->fevd[h][j][i] = squares[j][i]/total[i];
    }
}

typedef struct { const Input *in; Output *out; int count; } Batch;
static void *worker(void *data) {
    Batch *b = data;
    for (int i = 0; i < b->count; ++i) compute(b->in+i, b->out+i);
    return NULL;
}

static long long ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int threads = atoi(argv[2]);
    if (threads < 1 || threads > 64) return 1;
    pthread_t ids[64];
    Batch batches[64];
    int count = atoi(argv[1]);
    if (count <= 0) return 1;
    Input *in = calloc(count, sizeof(Input));
    Output *out = calloc(count, sizeof(Output));
    if (!in || !out || fread(in, sizeof(Input), count, stdin) != (size_t)count) return 1;
    for (int r = 0; r < 11; ++r) {
        long long start = ns();
        int size = (count+threads-1)/threads, jobs = 0;
        for (int i = 0; i < count; i+=size) {
            batches[jobs] = (Batch){in+i, out+i, count-i < size ? count-i : size};
            if (pthread_create(&ids[jobs], NULL, worker, &batches[jobs])) return 1;
            ++jobs;
        }
        for (int j = 0; j < jobs; ++j) if (pthread_join(ids[j], NULL)) return 1;
        __asm__ volatile("" : : "r"(out) : "memory");
        long long elapsed = ns() - start;
        if (r >= 2) fprintf(stderr, "%lld\n", elapsed);
    }
    int ok = fwrite(out, sizeof(Output), count, stdout) == (size_t)count;
    free(in);
    free(out);
    return !ok;
}
