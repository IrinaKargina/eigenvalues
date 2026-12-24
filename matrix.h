#ifndef MATRIX_H
#define MATRIX_H

#include <stdio.h>

double f(int k, int n, int i, int j);
void matr_form(double *a, int n, int k, int p);
int matr_file(double *a, int n, const char *filename);
void print_matrix(const double *a, int l, int n, int m);
double compute_residual(int n, const double *a, const double *v, double lambda, int p);

#endif
