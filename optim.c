/* interface to implement l-BFGS-B and Newton-CG for nonlinear optimization */
#include "optim.h"

static double bound_value(const optim_t *opt, int i, double value)
{
  return fmax(opt->xmin[i], fmin(opt->xmax[i], value));
}

static void project_direction(int n, const double *x, const double *xmin,
                              const double *xmax, double *d)
{
  int i;

  for (i = 0; i < n; ++i) {
    if (d[i] > 0.0 && x[i] >= xmax[i]) {
      d[i] = 0.0;
    }
    if (d[i] < 0.0 && x[i] <= xmin[i]) {
      d[i] = 0.0;
    }
  }
}

static double projected_norm(const optim_t *opt)
{
  int i;
  double gi, norm = 0.0;

  for (i = 0; i < opt->n; ++i) {
    gi = opt->g[i];
    if (gi < 0.0) {
      gi = MAX(gi, opt->x[i] - opt->xmax[i]);
    } else {
      gi = MIN(gi, opt->x[i] - opt->xmin[i]);
    }
    norm = MAX(norm, fabs(gi));
  }
  return norm;
}

static bool optim_allocate_workspace(optim_t *opt)
{
  int n = opt->n;
  int m = opt->npair;

  opt->x = alloc1double(n);
  opt->g = alloc1double(n);
  opt->d = alloc1double(n);
  opt->xmin = alloc1double(n);
  opt->xmax = alloc1double(n);
  opt->x_prev = alloc1double(n);
  opt->g_prev = alloc1double(n);
  opt->trial_x = alloc1double(n);
  opt->trial_g = alloc1double(n);
  opt->q = alloc1double(n);
  opt->z = alloc1double(n);
  opt->bz = alloc1double(n);
  opt->step = alloc1double(n);
  opt->cg_r = alloc1double(n);
  opt->cg_p = alloc1double(n);
  opt->cg_bp = alloc1double(n);
  opt->sk = alloc2double(n, m);
  opt->yk = alloc2double(n, m);
  opt->u = alloc2double(n, 2 * m);
  opt->ud = alloc1double(2 * m);
  opt->uz = alloc1double(2 * m);
  opt->free_var = (unsigned char *)alloc1(n, sizeof(unsigned char));
  opt->breaks = (optim_breakpoint *)alloc1(n, sizeof(optim_breakpoint));

  return opt->x && opt->g && opt->d && opt->xmin && opt->xmax && opt->x_prev &&
         opt->g_prev && opt->trial_x && opt->trial_g && opt->q && opt->z &&
         opt->bz && opt->step && opt->cg_r && opt->cg_p && opt->cg_bp &&
         opt->sk && opt->yk && opt->u && opt->ud && opt->uz && opt->free_var &&
         opt->breaks;
}

static void optim_print_header(const optim_t *opt)
{
  if (!opt->verb) {
    return;
  }
  printf("method: %s\n", optim_method_name(opt->method));
  printf("dimension: %d\n", opt->n);
  printf("l-BFGS memory length: %d\n", opt->npair);
  printf("maximum iterations: %d\n", opt->niter);
  printf("gradient tolerance: %3.2e\n", opt->gtol);
  printf("function tolerance: %3.2e\n", opt->ftol);
  printf("maximum line-search iterations: %d\n", opt->nls);
  printf("initial step length: alpha=%g\n", opt->alpha0);
}

static void optim_log_iteration(FILE *fp, optim_t *opt)
{
  if (!fp) {
    return;
  }
  fprintf(fp, "%6d %14.6e %14.6e %14.6e %10.4e %6d %8d\n",
          opt->iter, opt->fk, opt->fk / opt->f0, opt->gk_norm,
          opt->alpha, opt->ils, opt->igrad);
}

/* B v = theta v + sum_j sign[j] (u[j]^T v) u[j], with rank <= 2*npair. */
static void hessian_product(const optim_t *opt, const double *v, double *bv)
{
  int i, j;

  for (i = 0; i < opt->n; ++i) {
    bv[i] = opt->theta * v[i];
  }
  for (j = 0; j < opt->rank; ++j) {
    const double *u = opt->u[j];
    double uv = dotprod(opt->n, u, v);
    double sign = (j % 2) ? 1.0 : -1.0;

    for (i = 0; i < opt->n; ++i) {
      bv[i] += sign * uv * u[i];
    }
  }
}

/* Replay the BFGS recursion to build the signed rank-one representation
   B = theta I + sum_j sign[j] u[j] u[j]^T from the stored (s, y) pairs. */
static bool lbfgs_build_hessian(optim_t *opt)
{
  int i, k, n = opt->n;
  double *s, *y, *uneg, *upos;
  double a, b;
  double sbs, sy, theta;

  opt->rank = 0;
  opt->theta = 1.0;
  if (opt->kpair <= 0) {
    return true;
  }

  s = opt->sk[opt->kpair - 1];
  y = opt->yk[opt->kpair - 1];
  sy = dotprod(n, s, y);
  if (!(sy > 0.0) || !isfinite(sy)) {
    return false;
  }
  theta = dotprod(n, y, y) / sy;
  if (!isfinite(theta) || theta <= 0.0) {
    return false;
  }
  opt->theta = theta;

  for (k = 0; k < opt->kpair; ++k) {
    s = opt->sk[k];
    y = opt->yk[k];
    hessian_product(opt, s, opt->q);
    sbs = dotprod(n, s, opt->q);
    sy = dotprod(n, s, y);
    if (!(sbs > 0.0) || !isfinite(sbs) || !(sy > 0.0)) {
      return false;
    }

    uneg = opt->u[opt->rank];
    upos = opt->u[opt->rank + 1];
    a = 1.0 / sqrt(sbs);
    b = 1.0 / sqrt(sy);
    for (i = 0; i < n; ++i) {
      uneg[i] = opt->q[i] * a;
      upos[i] = y[i] * b;
      if (!isfinite(uneg[i]) || !isfinite(upos[i])) {
        return false;
      }
    }
    opt->rank += 2;
  }
  return true;
}

static int compare_breakpoints(const void *pa, const void *pb)
{
  const optim_breakpoint *a = pa;
  const optim_breakpoint *b = pb;

  return (a->time > b->time) - (a->time < b->time);
}

/* Find the first local minimum of q(P[x-t*g]-x) along the piecewise-linear
   projected path. The products U^T d and U^T z are carried from interval to
   interval, so each breakpoint costs O(npair) rather than a model rebuild. */
static bool lbfgs_cauchy_point(optim_t *opt)
{
  int i, j, k, next, nb = 0, n = opt->n;
  double d2 = 0.0, gd = 0.0, dz = 0.0, t = 0.0;
  double deriv, curv, optimum, interval;
  double d, hit;

  for (i = 0; i < n; ++i) {
    d = -opt->g[i];
    if ((d < 0.0 && opt->x[i] <= opt->xmin[i]) ||
        (d > 0.0 && opt->x[i] >= opt->xmax[i])) {
      d = 0.0;
    }
    opt->d[i] = d;
    d2 += d * d;
    gd += opt->g[i] * d;

    hit = INFINITY;
    if (d < 0.0 && isfinite(opt->xmin[i])) {
      hit = (opt->xmin[i] - opt->x[i]) / d;
    }
    if (d > 0.0 && isfinite(opt->xmax[i])) {
      hit = (opt->xmax[i] - opt->x[i]) / d;
    }
    if (isfinite(hit)) {
      opt->breaks[nb].time = hit;
      opt->breaks[nb].index = i;
      nb += 1;
    }
  }

  qsort(opt->breaks, nb, sizeof(optim_breakpoint), compare_breakpoints);
  for (j = 0; j < opt->rank; ++j) {
    opt->ud[j] = dotprod(n, opt->u[j], opt->d);
    opt->uz[j] = 0.0;
  }

  next = 0;
  while (d2 > 0.0) {
    deriv = gd + opt->theta * dz;
    curv = opt->theta * d2;
    for (j = 0; j < opt->rank; ++j) {
      double sign = (j % 2) ? 1.0 : -1.0;
      deriv += sign * opt->uz[j] * opt->ud[j];
      curv += sign * opt->ud[j] * opt->ud[j];
    }
    if (deriv >= 0.0) {
      break;
    }
    if (!(curv > 0.0) || !isfinite(curv)) {
      return false;
    }

    optimum = -deriv / curv;
    interval = (next < nb) ? opt->breaks[next].time - t : INFINITY;
    if (optimum < interval || next == nb) {
      t += optimum;
      break;
    }

    t += interval;
    dz += interval * d2;
    for (j = 0; j < opt->rank; ++j) {
      opt->uz[j] += interval * opt->ud[j];
    }

    /* process coincident breakpoints together */
    hit = opt->breaks[next].time;
    do {
      i = opt->breaks[next].index;
      next += 1;
      d = opt->d[i];
      d2 -= d * d;
      gd -= opt->g[i] * d;
      dz -= t * d * d;
      for (j = 0; j < opt->rank; ++j) {
        opt->ud[j] -= opt->u[j][i] * d;
      }
      opt->d[i] = 0.0;
    } while (next < nb && opt->breaks[next].time == hit);
  }

  for (i = 0; i < n; ++i) {
    opt->trial_x[i] = bound_value(opt, i,
                                  (opt->x[i] - t * opt->g[i]));
  }
  for (k = 0; k < next; ++k) {
    i = opt->breaks[k].index;
    opt->trial_x[i] = (opt->g[i] > 0.0) ? opt->xmin[i] : opt->xmax[i];
  }
  for (i = 0; i < n; ++i) {
    opt->z[i] = opt->trial_x[i] - opt->x[i];
    opt->free_var[i] = (opt->trial_x[i] > opt->xmin[i] &&
                        opt->trial_x[i] < opt->xmax[i]);
    if (!isfinite(opt->z[i])) {
      return false;
    }
  }
  return true;
}

/* Minimize the model over the free variables by CG on
   B_FF p = -(g + B z)_F, then truncate the step at the first bound. */
static void lbfgs_subspace_minimize(optim_t *opt)
{
  int i, k, n = opt->n, limit;
  double rr, initial_rr, curvature, alpha, new_rr, beta;
  double target;

  hessian_product(opt, opt->z, opt->bz);
  for (i = 0; i < n; ++i) {
    opt->cg_r[i] = opt->free_var[i] ? -opt->g[i] - opt->bz[i] : 0.0;
    opt->cg_p[i] = opt->cg_r[i];
    opt->step[i] = 0.0;
  }

  rr = dotprod(n, opt->cg_r, opt->cg_r);
  initial_rr = rr;
  limit = 2 * opt->rank + 10;
  if (limit > n) {
    limit = n;
  }
  for (k = 0; k < limit && rr > initial_rr * 1e-20 && rr > DBL_MIN; ++k) {
    hessian_product(opt, opt->cg_p, opt->cg_bp);
    for (i = 0; i < n; ++i) {
      if (!opt->free_var[i]) {
        opt->cg_bp[i] = 0.0;
      }
    }

    curvature = dotprod(n, opt->cg_p, opt->cg_bp);
    if (!(curvature > 0.0) || !isfinite(curvature)) {
      break;
    }
    alpha = rr / curvature;
    for (i = 0; i < n; ++i) {
      opt->step[i] += alpha * opt->cg_p[i];
      opt->cg_r[i] -= alpha * opt->cg_bp[i];
    }

    new_rr = dotprod(n, opt->cg_r, opt->cg_r);
    beta = new_rr / rr;
    for (i = 0; i < n; ++i) {
      opt->cg_p[i] = opt->cg_r[i] + beta * opt->cg_p[i];
    }
    rr = new_rr;
  }

  alpha = 1.0;
  for (i = 0; i < n; ++i) {
    if (opt->step[i] > 0.0) {
      alpha = fmin(alpha,
                   (opt->xmax[i] - opt->trial_x[i]) / opt->step[i]);
    }
    if (opt->step[i] < 0.0) {
      alpha = fmin(alpha,
                   (opt->xmin[i] - opt->trial_x[i]) / opt->step[i]);
    }
  }
  for (i = 0; i < n; ++i) {
    target = bound_value(opt, i, opt->trial_x[i] + alpha * opt->step[i]);
    opt->d[i] = target - opt->x[i];
  }

  /* roundoff or an incomplete CG solve must not destroy descent */
  if (!(dotprod(n, opt->g, opt->d) < 0.0)) {
    memcpy(opt->d, opt->z, n * sizeof(double));
  }
}

/* Append the accepted curvature pair if it is sufficiently positive.
   z and bz are free after the subspace solve, so they hold s and y here. */
static void lbfgs_append_pair(optim_t *opt)
{
  int i, j, n = opt->n;
  double *s = opt->z;
  double *y = opt->bz;
  double sy, yy, descent;

  for (i = 0; i < n; ++i) {
    s[i] = opt->x[i] - opt->x_prev[i];
    y[i] = opt->g[i] - opt->g_prev[i];
  }

  sy = dotprod(n, s, y);
  yy = dotprod(n, y, y);
  descent = -dotprod(n, s, opt->g_prev);
  if (!isfinite(sy) || !isfinite(yy) || !(yy > 0.0) ||
      !(sy > DBL_EPSILON * fmax(descent, 0.0)) || !(sy > DBL_MIN)) {
    if (opt->verb) {
      printf("Discarding L-BFGS pair with nonpositive curvature.\n");
    }
    return;
  }

  if (opt->kpair == opt->npair) {
    for (j = 0; j < opt->npair - 1; ++j) {
      memcpy(opt->sk[j], opt->sk[j + 1], n * sizeof(double));
      memcpy(opt->yk[j], opt->yk[j + 1], n * sizeof(double));
    }
    opt->kpair -= 1;
  }
  memcpy(opt->sk[opt->kpair], s, n * sizeof(double));
  memcpy(opt->yk[opt->kpair], y, n * sizeof(double));
  opt->kpair += 1;
}

static void optim_choose_direction(optim_t *opt, optim_Hv Hv)
{
  int i;
  double beta_num, beta_den, beta;

  switch (opt->method) {
    case OPTIM_METHOD_NEWTON_CG:
      if (Hv) {
        cg_solve(opt->n, opt->x, opt->g, opt->d, Hv, opt);
      } else {
        flipsign(opt->n, opt->g, opt->d);
      }
      break;
    case OPTIM_METHOD_NLCG:
      if (opt->iter == 0) {
        flipsign(opt->n, opt->g, opt->d);
      } else {
        beta_num = dotprod(opt->n, opt->g, opt->g);
        beta_den = dotprod(opt->n, opt->g_prev, opt->g_prev);
        beta = (beta_den > 0.0) ? beta_num / beta_den : 0.0;
        for (i = 0; i < opt->n; ++i) {
          opt->d[i] = -opt->g[i] + beta * opt->d[i];
        }
      }
      memcpy(opt->g_prev, opt->g, opt->n * sizeof(double));
      break;
    case OPTIM_METHOD_LBFGS:
    default:
      memcpy(opt->x_prev, opt->x, opt->n * sizeof(double));
      memcpy(opt->g_prev, opt->g, opt->n * sizeof(double));
      if (!lbfgs_build_hessian(opt) || !lbfgs_cauchy_point(opt)) {
        opt->kpair = 0;
        if (opt->verb) {
          printf("Restarting L-BFGS with identity Hessian.\n");
        }
        if (!lbfgs_build_hessian(opt) || !lbfgs_cauchy_point(opt)) {
          flipsign(opt->n, opt->g, opt->d);
          break;
        }
      }
      lbfgs_subspace_minimize(opt);
      break;
  }
}

double l2norm(int n, const double *a)
{
  int i;
  double sum = 0.0;

  for (i = 0; i < n; ++i) {
    sum += a[i] * a[i];
  }
  return sqrt(sum);
}

double dotprod(int n, const double *a, const double *b)
{
  int i;
  double sum = 0.0;

  for (i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

void flipsign(int n, const double *a, double *b)
{
  int i;
  for (i = 0; i < n; ++i) {
    b[i] = -a[i];
  }
}

bool optim_init(optim_t *opt, int n)
{
  int i;

  opt->n = n;
  if (opt->n <= 0 || opt->npair <= 0) {
    return false;
  }

  if (!optim_allocate_workspace(opt)) {
    optim_free(opt);
    return false;
  }

  for (i = 0; i < opt->n; ++i) {
    opt->xmin[i] = -INFINITY;
    opt->xmax[i] = INFINITY;
  }

  return true;
}

void optim_free(optim_t *opt)
{
  if (!opt) {
    return;
  }
  free1double(opt->x);
  free1double(opt->g);
  free1double(opt->d);
  free1double(opt->xmin);
  free1double(opt->xmax);
  free1double(opt->x_prev);
  free1double(opt->g_prev);
  free1double(opt->trial_x);
  free1double(opt->trial_g);
  free1double(opt->q);
  free1double(opt->z);
  free1double(opt->bz);
  free1double(opt->step);
  free1double(opt->cg_r);
  free1double(opt->cg_p);
  free1double(opt->cg_bp);
  if (opt->sk) {
    free2double(opt->sk);
  }
  if (opt->yk) {
    free2double(opt->yk);
  }
  if (opt->u) {
    free2double(opt->u);
  }
  free1double(opt->ud);
  free1double(opt->uz);
  free1(opt->free_var);
  free1(opt->breaks);
  memset(opt, 0, sizeof(*opt));
}

const char *optim_method_name(int method)
{
  switch (method) {
    case OPTIM_METHOD_NEWTON_CG:
      return "Newton-CG";
    case OPTIM_METHOD_NLCG:
      return "Nonlinear CG";
    case OPTIM_METHOD_LBFGS:
    default:
      return "L-BFGS-B";
  }
}

void boundx(double *x, int n, const double *xmin, const double *xmax)
{
  int i;
  for (i = 0; i < n; ++i) {
    if (x[i] < xmin[i]) {
      x[i] = xmin[i];
    }
    if (x[i] > xmax[i]) {
      x[i] = xmax[i];
    }
  }
}

/* Strong-Wolfe line search by bracketing and bisection. A feasible endpoint
   satisfying Armijo is also accepted when a bound prevents the Wolfe test. */
void line_search(int n, double *x, double *g, double *d, optim_fg fg, optim_t *opt)
{
  int i, trial, changed, valid, bracketed = 0;
  double slope0, max_step = INFINITY;
  double a, prev_a = 0.0, prev_f = opt->fk;
  double low = 0.0, high = 0.0, flow = opt->fk;
  double fa, slope, armijo;

  opt->ls_fail = 1;
  opt->ils = 0;
  project_direction(n, x, opt->xmin, opt->xmax, d);
  slope0 = dotprod(n, g, d);
  if (!(slope0 < 0.0) || !isfinite(slope0)) {
    if (opt->verb) {
      printf("Search direction is not descent. Falling back to steepest descent.\n");
    }
    flipsign(n, g, d);
    project_direction(n, x, opt->xmin, opt->xmax, d);
    slope0 = dotprod(n, g, d);
    if (!(slope0 < 0.0) || !isfinite(slope0)) {
      return;
    }
  }

  for (i = 0; i < n; ++i) {
    if (d[i] > 0.0) {
      max_step = fmin(max_step, (opt->xmax[i] - x[i]) / d[i]);
    }
    if (d[i] < 0.0) {
      max_step = fmin(max_step, (opt->xmin[i] - x[i]) / d[i]);
    }
  }
  if (!(max_step > 0.0)) {
    return;
  }

  a = fmin((opt->alpha0 > 0.0) ? opt->alpha0 : 1.0, max_step);
  for (trial = 0; trial < opt->nls; ++trial) {
    changed = 0;
    for (i = 0; i < n; ++i) {
      opt->trial_x[i] = bound_value(opt, i, x[i] + a * d[i]);
      if (opt->trial_x[i] != x[i]) {
        changed = 1;
      }
    }
    if (!changed) {
      return;
    }

    fa = fg(opt->trial_x, opt->trial_g);
    opt->igrad += 1;
    valid = isfinite(fa);
    for (i = 0; valid && i < n; ++i) {
      valid = isfinite(opt->trial_g[i]);
    }
    slope = valid ? dotprod(n, opt->trial_g, d) : NAN;
    armijo = valid && fa <= opt->fk + opt->c1 * a * slope0;

    if (armijo && (fabs(slope) <= -opt->c2 * slope0 ||
                   (a == max_step && slope < 0.0))) {
      opt->alpha = a;
      opt->fk = fa;
      opt->ils = trial;
      opt->ls_fail = 0;
      memcpy(x, opt->trial_x, n * sizeof(double));
      memcpy(g, opt->trial_g, n * sizeof(double));
      return;
    }

    if (!bracketed) {
      if (!armijo || (trial > 0 && fa >= prev_f)) {
        low = prev_a;
        flow = prev_f;
        high = a;
        bracketed = 1;
      } else if (slope >= 0.0) {
        low = a;
        flow = fa;
        high = prev_a;
        bracketed = 1;
      } else {
        prev_a = a;
        prev_f = fa;
        a = fmin(2.0 * a, max_step);
        if (!isfinite(a) || a == prev_a) {
          return;
        }
        continue;
      }
    } else {
      if (!armijo || fa >= flow) {
        high = a;
      } else {
        if (slope * (high - low) >= 0.0) {
          high = low;
        }
        low = a;
        flow = fa;
      }
    }

    a = low + 0.5 * (high - low);
    if (a == low || a == high) {
      return;
    }
  }
}

void cg_solve(int n, const double *x, const double *g, double *d, optim_Hv Hv, optim_t *opt)
{
  int i, k;
  double rsold = 0.0, rsnew = 0.0, rs0, pAp, alpha, beta;
  double tol = 1e-3;
  double *r = opt->trial_g;
  double *p = opt->trial_x;
  double *Ap = opt->q;

  memset(d, 0, n * sizeof(double));
  for (i = 0; i < n; ++i) {
    r[i] = -g[i];
    p[i] = r[i];
    rsold += r[i] * r[i];
  }

  rs0 = rsold;
  if (rs0 <= 0.0) {
    flipsign(n, g, d);
    return;
  }

  for (k = 0; k < opt->ncg; ++k) {
    Hv(x, p, Ap);
    pAp = dotprod(n, p, Ap);
    if (pAp <= 1e-12) {
      flipsign(n, g, d);
      return;
    }

    alpha = rsold / pAp;
    rsnew = 0.0;
    for (i = 0; i < n; ++i) {
      d[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rsnew += r[i] * r[i];
    }

    if (opt->verb) {
      printf("===== CG %d, |r|^2=%e =====\n", k, rsnew);
    }
    if (rsnew < tol * rs0) {
      return;
    }

    beta = rsnew / rsold;
    for (i = 0; i < n; ++i) {
      p[i] = r[i] + beta * p[i];
    }
    rsold = rsnew;
  }
}

int optim_run(optim_t *opt, optim_fg fg, optim_Hv Hv)
{
  FILE *fp = NULL;
  double f_old, scale;

  if (!opt || !fg || !opt->x || !opt->g || !opt->d) {
    return OPTIM_STATUS_LINE_SEARCH_FAILED;
  }

  opt->igrad = 0;
  opt->iter = 0;
  opt->ils = 0;
  opt->kpair = 0;
  opt->rank = 0;
  opt->theta = 1.0;
  opt->ls_fail = 0;
  opt->status = OPTIM_STATUS_RUNNING;
  opt->alpha = (opt->alpha0 > 0.0) ? opt->alpha0 : 1.0;

  boundx(opt->x, opt->n, opt->xmin, opt->xmax);
  opt->f0 = fg(opt->x, opt->g);
  opt->fk = opt->f0;
  opt->igrad = 1;
  opt->gk_norm = l2norm(opt->n, opt->g);
  opt->pg_norm = projected_norm(opt);

  optim_print_header(opt);
  if (opt->verb) {
    fp = fopen("iterate.txt", "w");
    if (fp) {
      fprintf(fp, "================================================================================\n");
      fprintf(fp, "method: %s\n", optim_method_name(opt->method));
      fprintf(fp, "%6s %14s %14s %14s %10s %6s %8s\n",
              "iter", "fk", "fk/f0", "||gk||", "alpha", "nls", "ngrad");
      fprintf(fp, "================================================================================\n");
    }
    printf("iteration=%d fk=%g ||g||=%g\n", opt->iter, opt->fk, opt->gk_norm);
    optim_log_iteration(fp, opt);
  }

  while (1) {
    if (opt->pg_norm <= opt->gtol) {
      opt->status = OPTIM_STATUS_CONVERGED;
      break;
    }
    if (opt->iter >= opt->niter) {
      opt->status = OPTIM_STATUS_MAX_ITER;
      break;
    }

    f_old = opt->fk;
    optim_choose_direction(opt, Hv);
    line_search(opt->n, opt->x, opt->g, opt->d, fg, opt);
    if (opt->ls_fail && opt->method == OPTIM_METHOD_LBFGS && opt->kpair > 0) {
      opt->kpair = 0;
      if (opt->verb) {
        printf("Line search failed. Restarting L-BFGS with identity Hessian.\n");
      }
      optim_choose_direction(opt, Hv);
      line_search(opt->n, opt->x, opt->g, opt->d, fg, opt);
    }
    if (opt->ls_fail) {
      opt->status = OPTIM_STATUS_LINE_SEARCH_FAILED;
      break;
    }
    if (opt->method == OPTIM_METHOD_LBFGS) {
      lbfgs_append_pair(opt);
    }

    opt->iter += 1;
    opt->gk_norm = l2norm(opt->n, opt->g);
    opt->pg_norm = projected_norm(opt);
    if (opt->verb) {
      printf("iteration=%d fk=%g ||g||=%g\n", opt->iter, opt->fk, opt->gk_norm);
      optim_log_iteration(fp, opt);
    }

    scale = MAX(1.0, MAX(fabs(f_old), fabs(opt->fk)));
    if ((f_old - opt->fk) / scale <= opt->ftol) {
      opt->status = OPTIM_STATUS_CONVERGED;
      break;
    }
  }

  if (fp) {
    switch (opt->status) {
      case OPTIM_STATUS_CONVERGED:
        fprintf(fp, "==> Convergence reached.\n");
        break;
      case OPTIM_STATUS_MAX_ITER:
        fprintf(fp, "==> Maximum iteration number reached.\n");
        break;
      case OPTIM_STATUS_LINE_SEARCH_FAILED:
        fprintf(fp, "==> Line search failed.\n");
        break;
      default:
        break;
    }
    fclose(fp);
  }

  if (opt->verb) {
    int i;
    printf("final x:");
    for (i = 0; i < opt->n; ++i) {
      printf(" %g", opt->x[i]);
    }
    printf("\n");
  }

  return opt->status;
}
