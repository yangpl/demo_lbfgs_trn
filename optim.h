#ifndef OPTIM_H
#define OPTIM_H

#include "cstd.h"

enum {
  OPTIM_METHOD_NEWTON_CG = 0,
  OPTIM_METHOD_LBFGS = 1,
  OPTIM_METHOD_NLCG = 2
};

enum {
  OPTIM_STATUS_RUNNING = 0,
  OPTIM_STATUS_CONVERGED = 1,
  OPTIM_STATUS_MAX_ITER = 2,
  OPTIM_STATUS_LINE_SEARCH_FAILED = 3
};

typedef double (*optim_fg)(const double *x, double *g);
typedef void (*optim_Hv)(const double *x, const double *v, double *Hv);

/* breakpoint of the piecewise-quadratic Cauchy path x(t) = P(x-t*g) */
typedef struct {
  double time;
  int index;
} optim_breakpoint;

typedef struct {
  int n;
  int method;
  int niter;
  int nls;
  int npair;
  int ncg;
  int verb;

  int iter;
  int ils;
  int igrad;
  int kpair;
  int rank;
  int status;
  int ls_fail;

  double gtol;
  double ftol;
  double c1;
  double c2;
  double alpha;
  double alpha0;
  double theta;
  double f0;
  double fk;
  double gk_norm;
  double pg_norm;

  double *x;
  double *g;
  double *d;
  double *xmin;
  double *xmax;
  double *x_prev;
  double *g_prev;
  double *trial_x;
  double *trial_g;
  double *q;
  double *z;
  double *bz;
  double *step;
  double *cg_r;
  double *cg_p;
  double *cg_bp;
  double **sk;
  double **yk;
  double **u;
  double *ud;
  double *uz;
  unsigned char *free_var;
  optim_breakpoint *breaks;
} optim_t;

double l2norm(int n, const double *a);
double dotprod(int n, const double *a, const double *b);
void flipsign(int n, const double *a, double *b);

void optim_config_defaults(optim_t *opt);
bool optim_init(optim_t *opt, int n);
void optim_free(optim_t *opt);
int optim_run(optim_t *opt, optim_fg fg, optim_Hv Hv);
const char *optim_method_name(int method);

void boundx(double *x, int n, const double *xmin, const double *xmax);
void line_search(int n, double *x, double *g, double *d, optim_fg fg, optim_t *opt);
void cg_solve(int n, const double *x, const double *g, double *d, optim_Hv Hv, optim_t *opt);

#endif
