/* driver for nonlinear optimization demos */
#include "optim.h"

void rosenbrock_init(int n, double *x);
double rosenbrock_fg(const double *x, double *g);
void rosenbrock_Hv(const double *x, const double *v, double *Hv);


int main(int argc, char **argv)
{
  int i, problem;
  optim_t opt;

  memset(&opt, 0, sizeof(opt));
  initargs(argc, argv);
  if(!getparint("verb", &opt.verb)) opt.verb = 1;
  if(!getparint("niter", &opt.niter)) opt.niter = 15000;
  if(!getparint("nls", &opt.nls)) opt.nls = 20;
  if(!getparint("npair", &opt.npair)) opt.npair = 10;
  if(!getparint("case", &problem)) problem = 0;//0=[-2,2];1=x0<=0.8;2=unbounded
  if(!getparint("method", &opt.method)) opt.method = 1;//0=NewtonCG;1=LBFGS;2=NLCG
  if(!getparint("ncg", &opt.ncg)) opt.ncg = 5;
  if(!getpardouble("gtol", &opt.gtol)) opt.gtol = 1e-5;
  if(!getpardouble("ftol", &opt.ftol)) opt.ftol = 2.22e-9;
  if(!getpardouble("c1", &opt.c1)) opt.c1 = 1e-4;
  if(!getpardouble("c2", &opt.c2)) opt.c2 = 0.9;
  if(!getpardouble("alpha", &opt.alpha0)) opt.alpha0 = 1.0;
  if(opt.alpha0 <= 0.0) opt.alpha0 = 1.0;
  opt.alpha = opt.alpha0;

  if (problem < 0 || problem > 2) {
    fprintf(stderr, "case must be 0, 1, or 2\n");
    return EXIT_FAILURE;
  }
  if (!optim_init(&opt, 2)) {
    fprintf(stderr, "failed to initialize optimizer\n");
    return EXIT_FAILURE;
  }

  if (opt.npair <= 0) {
    fprintf(stderr, "npair must be positive\n");
    optim_free(&opt);
    return EXIT_FAILURE;
  }

  for (i = 0; i < opt.n; ++i) {
    opt.xmin[i] = (problem == 2) ? -INFINITY : -2.0;
    opt.xmax[i] = (problem == 2) ? INFINITY : 2.0;
  }
  if (problem == 1) {
    opt.xmax[0] = 0.8;
  }

  rosenbrock_init(opt.n, opt.x);
  if (opt.method == OPTIM_METHOD_NEWTON_CG) {
    if (optim_run(&opt, rosenbrock_fg, rosenbrock_Hv) == OPTIM_STATUS_LINE_SEARCH_FAILED) {
      optim_free(&opt);
      return EXIT_FAILURE;
    }
  } else {
    if (optim_run(&opt, rosenbrock_fg, NULL) == OPTIM_STATUS_LINE_SEARCH_FAILED) {
      optim_free(&opt);
      return EXIT_FAILURE;
    }
  }

  optim_free(&opt);
  return EXIT_SUCCESS;
}
