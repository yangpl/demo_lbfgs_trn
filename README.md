# demo_lbfgs_trn

Small nonlinear-optimization demo for the 2D Rosenbrock problem.

Developer: Pengliang Yang

E-mail: ypl.2100@gmail.com

Implemented methods:

- `method=0`: Newton-CG / truncated Newton
- `method=1`: L-BFGS-B (limited-memory BFGS with bounds)
- `method=2`: nonlinear CG

## Build

```sh
make
```

## Run

```sh
./main
./main case=1
./main case=2
./main method=0
./main method=1 npair=7
./main method=2 alpha=0.5
```

## API

Core callbacks:

- `optim_fg`: objective and gradient
- `optim_Hv`: Hessian-vector product

Main entry point:

- `optim_run(optim_t *opt, optim_fg fg, optim_Hv Hv)`

Usage by method:

- L-BFGS-B and nonlinear CG only need `fg`, so pass `Hv=NULL`
- Newton-CG needs both `fg` and `Hv`

## Parameters

- `method`: `0` Newton-CG, `1` L-BFGS-B, `2` nonlinear CG
- `niter`: maximum number of outer iterations
- `nls`: maximum number of line-search iterations
- `npair`: L-BFGS memory length
- `ncg`: maximum number of inner CG iterations for Newton-CG
- `gtol`: absolute projected-gradient stopping tolerance
- `ftol`: relative function-reduction stopping tolerance
- `c1`, `c2`: Armijo and strong-Wolfe line-search constants
- `alpha`: initial line-search trial step
- `case`: `0` box `[-2,2]`, `1` box `[-2,2]` with `x[0] <= 0.8`, `2` unbounded
- `verb=1`: print progress and write `iterate.txt`

## L-BFGS-B method

The L-BFGS path uses a bounded limited-memory BFGS iteration:

1. Rebuild the limited-memory Hessian
   `B = theta I + sum_j sign[j] u[j] u[j]^T`
   from the stored `(s, y)` pairs.
2. Compute the generalized Cauchy point along the projected path
   `P(x - t g)`, breaking the path at each variable bound.
3. Minimize the quadratic model on the free variables with conjugate
   gradients, truncating the step at the first bound.
4. Run a strong-Wolfe line search with bracketing and bisection.
5. Store the accepted `(s, y)` pair when its curvature is sufficiently
   positive.

The Hessian is never formed as an `n` by `n` matrix, so the cost stays
`O(n * npair)` per Hessian-vector product. The solver uses double precision,
and the default options match `../demo_lbfgsb` (`npair=10`, `gtol=1e-5`,
`ftol=2.22e-9`, `nls=20`). The stopping test uses the infinity norm of the
projected-gradient step, so a variable sitting on an active bound does not
prevent convergence. The starting point is first projected into the feasible
box. If the model or line search fails with stored history, the history is
cleared and the step is retried once with an identity Hessian.

## Notes

- The default start point is `(-1.2, 1)`.
- The default box is `[-2, 2]`; `case=2` removes the bounds.
- The Rosenbrock minimizer is `(1, 1)`.
- For the default case, L-BFGS-B takes 37 iterations and 52 evaluations,
  reaching `f = 2.296e-19`, matching `../demo_lbfgsb`.
- Newton-CG also converges to `(1, 1)`, but usually needs more evaluations
  than L-BFGS-B.
- The iteration history is written to `iterate.txt` with fixed-width aligned
  columns.
