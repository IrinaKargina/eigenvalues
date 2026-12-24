#define _POSIX_C_SOURCE 200112L
#include "solve.h"
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
 
typedef struct {
    int total;
    volatile int count;
    volatile int sense;
} SpinBarrier;
 
typedef struct {
    int n;
    const double *a;
    double *v;
    double *y;
    double eps;
    int num_threads;
    int max_iter;
    int iter;
    double lambda_new;
    double *partial_dot;
    double *partial_norm2;
    double *partial_res2;
    SpinBarrier barrier;
} SolveShared;
 
typedef struct {
    SolveShared *shared;
    int tid;
} SolveWorkerArg;
 
static void spin_barrier_init(SpinBarrier *b, int total) {
    b->total = total;
    b->count = total;
    b->sense = 0;
}
 
static void spin_barrier_wait(SpinBarrier *b, int *local_sense) {
    int my_sense;
    int spin;
 
    my_sense = !(*local_sense);
    *local_sense = my_sense;
 
    if (__atomic_sub_fetch(&b->count, 1, __ATOMIC_ACQ_REL) == 0) {
        __atomic_store_n(&b->count, b->total, __ATOMIC_RELAXED);
        __atomic_store_n(&b->sense, my_sense, __ATOMIC_RELEASE);
    } else {
        spin = 0;
        while (__atomic_load_n(&b->sense, __ATOMIC_ACQUIRE) != my_sense) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            spin++;
            if (spin > 10000) {
                sched_yield();
                spin = 0;
            }
        }
    }
}
 
static void *solve_worker(void *arg) {
    SolveWorkerArg *warg;
    SolveShared *shared;
    int tid, num_threads, n, max_iter, iter, local_sense;
    int i, j, t;
    int row_start, row_end;
    const double * __restrict__ a;
    const double * __restrict__ r0;
    const double * __restrict__ r1;
    double * __restrict__ v;
    double * __restrict__ y;
    double eps;
    double v0, v1, v2, v3;
    double s00, s01, s02, s03;
    double s10, s11, s12, s13;
    double sum0, sum1;
    double local_dot, local_norm2, local_res2;
    double total_dot, total_norm2, total_res2;
    double lambda_cur, norm_y, inv_norm, diff, res;
 
    warg = (SolveWorkerArg *)arg;
    shared = warg->shared;
    tid = warg->tid;
 
    n = shared->n;
    num_threads = shared->num_threads;
    max_iter = shared->max_iter;
    a = shared->a;
    v = shared->v;
    y = shared->y;
    eps = shared->eps;
 
    row_start = (int)(((long)n * tid) / num_threads);
    row_end = (int)(((long)n * (tid + 1)) / num_threads);
    iter = 0;
    local_sense = 0;
 
    while (1) {
        local_dot = 0.0;
        local_norm2 = 0.0;
 
        
        for (i = row_start; i + 1 < row_end; i += 2) { // перемножение теперь по 2 строки 2x4, было 4x4
            r0 = a + (size_t)(i + 0) * (size_t)n;
            r1 = a + (size_t)(i + 1) * (size_t)n;
 
            s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0;
            s10 = 0.0; s11 = 0.0; s12 = 0.0; s13 = 0.0;
 
            for (j = 0; j + 3 < n; j += 4) {
                v0 = v[j + 0];
                v1 = v[j + 1];
                v2 = v[j + 2];
                v3 = v[j + 3];
 
                s00 += r0[j + 0] * v0; s01 += r0[j + 1] * v1;
                s02 += r0[j + 2] * v2; s03 += r0[j + 3] * v3;
 
                s10 += r1[j + 0] * v0; s11 += r1[j + 1] * v1;
                s12 += r1[j + 2] * v2; s13 += r1[j + 3] * v3;
            }
            for (; j < n; j++) {
                v0 = v[j];
                s00 += r0[j] * v0;
                s10 += r1[j] * v0;
            }
 
            sum0 = (s00 + s01) + (s02 + s03);
            sum1 = (s10 + s11) + (s12 + s13);
 
            y[i + 0] = sum0;
            y[i + 1] = sum1;
 
            local_dot += sum0 * v[i + 0] + sum1 * v[i + 1];
            local_norm2 += sum0 * sum0 + sum1 * sum1;
        }
 
        if (i < row_end) {
            r0 = a + (size_t)i * (size_t)n;
            s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0;
 
            for (j = 0; j + 3 < n; j += 4) {
                s00 += r0[j + 0] * v[j + 0];
                s01 += r0[j + 1] * v[j + 1];
                s02 += r0[j + 2] * v[j + 2];
                s03 += r0[j + 3] * v[j + 3];
            }
            for (; j < n; j++) {
                s00 += r0[j] * v[j];
            }
 
            sum0 = (s00 + s01) + (s02 + s03);
            y[i] = sum0;
            local_dot += sum0 * v[i];
            local_norm2 += sum0 * sum0;
        }
 
        shared->partial_dot[tid] = local_dot;
        shared->partial_norm2[tid] = local_norm2;
 
        spin_barrier_wait(&shared->barrier, &local_sense); // 1 barrier ждет готовности частичных лямбд и норм. далее каждый поток сам суммирует в общие
 
        total_dot = 0.0;
        total_norm2 = 0.0;
        for (t = 0; t < num_threads; t++) {
            total_dot += shared->partial_dot[t];
            total_norm2 += shared->partial_norm2[t];
        }
 
        lambda_cur = total_dot;
        norm_y = sqrt(total_norm2);
        iter++;
 
        if (!(norm_y > 0.0)) {
            if (tid == 0) {
                shared->lambda_new = 0.0;
                shared->iter = iter;
            }
            break;
        }
 
        inv_norm = (lambda_cur < 0.0) ? (-1.0 / norm_y) : (1.0 / norm_y);
 
        local_res2 = 0.0;
        for (i = row_start; i < row_end; i++) {
            diff = y[i] - lambda_cur * v[i];
            local_res2 += diff * diff;
            v[i] = y[i] * inv_norm; // новый вектор v единичной длины
        }
        shared->partial_res2[tid] = local_res2;
 
        spin_barrier_wait(&shared->barrier, &local_sense); // 2 barrier ждет для каждого потока diff, v[i], часть res
 
        total_res2 = 0.0;
        for (t = 0; t < num_threads; t++) {
            total_res2 += shared->partial_res2[t];
        }
        res = sqrt(total_res2);
 
        if (res <= eps * (1.0 + norm_y) || iter >= max_iter) { // условие остановки цикла
            if (tid == 0) {
                shared->lambda_new = lambda_cur;
                shared->iter = iter;
            }
            break;
        }
    }
 
    return NULL;
}
 
int solve(int n, const double *a, double *x, double eps, double *v, double *y, int p) {
    int i, num_threads;
    double norm2;
    SolveShared shared;
    pthread_t *threads;
    SolveWorkerArg *wargs;
 
    if (n <= 0 || !a || !x || !v || !y) {
        return -1;
    }
 
    num_threads = (p > n) ? n : p;
    if (num_threads < 1) {
        num_threads = 1;
    }
 
    norm2 = 0.0;
    for (i = 0; i < n; i++) {
        v[i] = 1.0 + 0.25 * sin((double)(i + 1)) + 0.25 * cos((double)(2 * i + 3));
        norm2 += v[i] * v[i];
    }
    norm2 = sqrt(norm2);
    for (i = 0; i < n; i++) {
        v[i] /= norm2;
    }
 
    threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    wargs = (SolveWorkerArg *)malloc((size_t)num_threads * sizeof(SolveWorkerArg));
    shared.partial_dot = (double *)malloc((size_t)num_threads * sizeof(double));
    shared.partial_norm2 = (double *)malloc((size_t)num_threads * sizeof(double));
    shared.partial_res2 = (double *)malloc((size_t)num_threads * sizeof(double));
 
    if (!threads || !wargs || !shared.partial_dot || !shared.partial_norm2 || !shared.partial_res2) {
        free(threads);
        free(wargs);
        free(shared.partial_dot);
        free(shared.partial_norm2);
        free(shared.partial_res2);
        return -1;
    }
 
    shared.n = n;
    shared.a = a;
    shared.v = v;
    shared.y = y;
    shared.eps = eps;
    shared.num_threads = num_threads;
    shared.max_iter = 100000;
    shared.iter = 0;
    shared.lambda_new = 0.0;
 
    spin_barrier_init(&shared.barrier, num_threads);
 
    for (i = 0; i < num_threads; i++) {
        wargs[i].shared = &shared;
        wargs[i].tid = i;
        pthread_create(&threads[i], NULL, solve_worker, &wargs[i]);
    }
 
    for (i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }
 
    x[0] = shared.lambda_new;
 
    free(threads);
    free(wargs);
    free(shared.partial_dot);
    free(shared.partial_norm2);
    free(shared.partial_res2);
 
    return shared.iter;
}
