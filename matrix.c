#include "matrix.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>

typedef struct {
    double *a;
    int n;
    int k;
    int p;
    int tid;
} MatrData;

typedef struct {
    const double *a;
    const double *v;
    double lambda;
    double *partial_res2;
    int n;
    int p;
    int tid;
} ResData;

double f(int k, int n, int i, int j) {
    int diff;

    switch (k) {
        case 1:
            return (double)(n - (i > j ? i : j) + 1);
        case 2:
            if (i == j) {
                return 2.0;
            }
            diff = i - j;
            if (diff == 1 || diff == -1) {
                return -1.0;
            }
            return 0.0;
        case 3:
            if (i == j && i < n) {
                return 1.0;
            }
            if (j == n) {
                return (double)i;
            }
            if (i == n) {
                return (double)j;
            }
            return 0.0;
        case 4:
            return 1.0 / (double)(i + j - 1);
        default:
            return 0.0;
    }
}

static void *matr_worker(void *arg) {
    MatrData *data;
    int n, k, p, tid, i, j;
    int row_start, row_end;
    double *a;

    data = (MatrData *)arg;
    a = data->a;
    n = data->n;
    k = data->k;
    p = data->p;
    tid = data->tid;

    row_start = (int)(((long)n * tid) / p);
    row_end = (int)(((long)n * (tid + 1)) / p);

    for (i = row_start; i < row_end; i++) {
        for (j = 0; j < n; j++) {
            a[(size_t)i * (size_t)n + (size_t)j] = f(k, n, i + 1, j + 1);
        }
    }

    return NULL;
}

void matr_form(double *a, int n, int k, int p) {
    int i, num_threads;
    pthread_t *threads;
    MatrData *tdata;

    num_threads = (p > n) ? n : p;
    if (num_threads < 1) {
        num_threads = 1;
    }

    threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    tdata = (MatrData *)malloc((size_t)num_threads * sizeof(MatrData));
    if (!threads || !tdata) {
        free(threads);
        free(tdata);
        return;
    }

    for (i = 0; i < num_threads; i++) {
        tdata[i].a = a;
        tdata[i].n = n;
        tdata[i].k = k;
        tdata[i].p = num_threads;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, matr_worker, &tdata[i]);
    }

    for (i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }

    free(threads);
    free(tdata);
}

int matr_file(double *a, int n, const char *filename) {
    int i, j;
    FILE *fp;

    fp = fopen(filename, "r");
    if (!fp) {
        return -1;
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (fscanf(fp, "%lf", &a[(size_t)i * (size_t)n + (size_t)j]) != 1) {
                fclose(fp);
                return -2;
            }
        }
    }

    fclose(fp);
    return 0;
}

void print_matrix(const double *a, int l, int n, int m) {
    int am_rows, am_cols, i, j;

    am_rows = (l < m) ? l : m;
    am_cols = (n < m) ? n : m;

    for (i = 0; i < am_rows; i++) {
        for (j = 0; j < am_cols; j++) {
            printf(" %10.3e", a[(size_t)i * (size_t)n + (size_t)j]);
        }
        printf("\n");
    }
}

static void *residual_worker(void *arg) {
    ResData *data;
    const double *a;
    const double *v;
    const double *row_ptr;
    double lambda, sum, diff, local_res2;
    int n, p, tid, i, j, row_start, row_end;

    data = (ResData *)arg;
    a = data->a;
    v = data->v;
    lambda = data->lambda;
    n = data->n;
    p = data->p;
    tid = data->tid;

    row_start = (int)(((long)n * tid) / p);
    row_end = (int)(((long)n * (tid + 1)) / p);

    local_res2 = 0.0;
    for (i = row_start; i < row_end; i++) {
        sum = 0.0;
        row_ptr = a + (size_t)i * (size_t)n;
        for (j = 0; j < n; j++) {
            sum += row_ptr[j] * v[j];
        }
        diff = sum - lambda * v[i];
        local_res2 += diff * diff;
    }

    data->partial_res2[tid] = local_res2;
    return NULL;
}

double compute_residual(int n, const double *a, const double *v, double lambda, int p) {
    int i, num_threads;
    double total_res2;
    pthread_t *threads;
    ResData *tdata;
    double *partial_res2;

    num_threads = (p > n) ? n : p;
    if (num_threads < 1) {
        num_threads = 1;
    }

    threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    tdata = (ResData *)malloc((size_t)num_threads * sizeof(ResData));
    partial_res2 = (double *)malloc((size_t)num_threads * sizeof(double));
    if (!threads || !tdata || !partial_res2) {
        free(threads);
        free(tdata);
        free(partial_res2);
        return -1.0;
    }

    for (i = 0; i < num_threads; i++) {
        tdata[i].a = a;
        tdata[i].v = v;
        tdata[i].lambda = lambda;
        tdata[i].partial_res2 = partial_res2;
        tdata[i].n = n;
        tdata[i].p = num_threads;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, residual_worker, &tdata[i]);
    }

    total_res2 = 0.0;
    for (i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
        total_res2 += partial_res2[i];
    }

    free(threads);
    free(tdata);
    free(partial_res2);

    return sqrt(total_res2);
}
