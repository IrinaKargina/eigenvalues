#include "matrix.h"
#include "solve.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <unistd.h>

static int parse_int(const char *str, int *val) {
    char *endptr;
    long tmp;

    if (!str || *str == '\0') {
        return -1;
    }
    tmp = strtol(str, &endptr, 10);
    if (*endptr != '\0') {
        return -1;
    }
    *val = (int)tmp;
    return 0;
}

static int parse_double(const char *str, double *val) {
    char *endptr;
    double tmp;

    if (!str || *str == '\0') {
        return -1;
    }
    tmp = strtod(str, &endptr);
    if (*endptr != '\0') {
        return -1;
    }
    *val = tmp;
    return 0;
}

int main(int argc, char *argv[]) {
    int n, m, k, p, iters, err;
    double eps, elapsed, res;
    const char *filename;
    double *a;
    double *x;
    double *v;
    double *y;
    struct timeval t_start, t_end;

    filename = NULL;
    p = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (p < 1) {
        p = 1;
    }

    if (argc < 5 || argc > 7) {
        fprintf(stderr, "Usage: %s n m eps k [filename] [threads]\n", argv[0]);
        return 1;
    }

    if (parse_int(argv[1], &n) != 0 || n <= 0) {
        fprintf(stderr, "Error: invalid matrix dimension n\n");
        return 1;
    }
    if (parse_int(argv[2], &m) != 0 || m < 0) {
        fprintf(stderr, "Error: invalid print count m\n");
        return 1;
    }
    if (parse_double(argv[3], &eps) != 0 || eps <= 0.0) {
        fprintf(stderr, "Error: invalid precision eps\n");
        return 1;
    }
    if (parse_int(argv[4], &k) != 0 || k < 0 || k > 4) {
        fprintf(stderr, "Error: invalid formula number k (must be 0..4)\n");
        return 1;
    }

    if (k == 0) {
        if (argc < 6) {
            fprintf(stderr, "Error: filename is required when k == 0\n");
            return 1;
        }
        filename = argv[5];
        if (argc == 7) {
            if (parse_int(argv[6], &p) != 0 || p <= 0) {
                fprintf(stderr, "Error: invalid threads count\n");
                return 1;
            }
        }
    } else {
        if (argc == 7) {
            fprintf(stderr, "Error: filename must not be provided when k != 0\n");
            return 1;
        }
        if (argc == 6) {
            if (parse_int(argv[5], &p) != 0 || p <= 0) {
                fprintf(stderr, "Error: invalid threads count (or extra filename when k != 0)\n");
                return 1;
            }
        }
    }

    a = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    x = (double *)malloc((size_t)n * sizeof(double));
    v = (double *)malloc((size_t)n * sizeof(double));
    y = (double *)malloc((size_t)n * sizeof(double));

    if (!a || !x || !v || !y) {
        fprintf(stderr, "Error: memory allocation failed\n");
        free(a);
        free(x);
        free(v);
        free(y);
        return 2;
    }

    if (k == 0) {
        err = matr_file(a, n, filename);
        if (err == -1) {
            fprintf(stderr, "Error: cannot open file '%s'\n", filename);
            free(a);
            free(x);
            free(v);
            free(y);
            return 3;
        }
        if (err == -2) {
            fprintf(stderr, "Error: file '%s' has insufficient data or invalid format\n", filename);
            free(a);
            free(x);
            free(v);
            free(y);
            return 3;
        }
    } else {
        matr_form(a, n, k, p);
    }

    printf("Matrix A:\n");
    print_matrix(a, n, n, m);

    gettimeofday(&t_start, NULL);
    iters = solve(n, a, x, eps, v, y, p);
    gettimeofday(&t_end, NULL);

    if (iters < 0) {
        fprintf(stderr, "Error: solver failed\n");
        free(a);
        free(x);
        free(v);
        free(y);
        return 4;
    }

    elapsed = (double)(t_end.tv_sec - t_start.tv_sec) +
              (double)(t_end.tv_usec - t_start.tv_usec) * 1e-6;

    printf("\nMax eigenvalue:\n");
    print_matrix(x, 1, 1, m);

    printf("Eigenvector:\n");
    print_matrix(v, 1, n, m);

    res = compute_residual(n, a, v, x[0], p);
    printf("\nResidual ||A*v - lambda*v|| = %10.3e\n", res);
    printf("Elapsed time: %.4f s (iterations: %d, threads: %d)\n", elapsed, iters, p);

    free(a);
    free(x);
    free(v);
    free(y);

    return 0;
}
