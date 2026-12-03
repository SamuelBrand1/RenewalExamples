# LaplaceLatents

Laplace-marginalised Gaussian-process renewal models: integrate the latent GP on
log Rₜ out with a Laplace approximation and run NUTS over the hyperparameters
only, then compare against the joint fit EpiNow2-style models use.

## Why

Rasmussen & Williams' Laplace treatment of a latent GP (their ch. 3) assumes a
likelihood that factorises over the latent values and is log-concave, so the
likelihood Hessian `W` is diagonal and positive semi-definite. If you
condition on observed incidence (EpiEstim/EpiLPS-style) the renewal term is
just an offset and that holds. With latent infections and a reporting delay
(EpiNow2-style) it does not:

```
log Rₜ = log R₀ + fₜ,  f = L_θ z,  z ~ N(0, I)
Iₜ = Rₜ Σₛ gₛ Iₜ₋ₛ,   μₜ = Σ_d ξ_d Iₜ₋d,   yₜ ~ NegBin(μₜ, ϕ)
```

Each `yₜ` depends on every `fₛ` with `s ≤ t`, so
`W = JᵀDJ − Σₜ ℓ'ₜ ∇²ηₜ` (with `η = log μ`) is dense and need not be
positive definite. At n ≈ 100–200 days that is still cheap linear algebra, but
it falls outside what off-the-shelf latent-Gaussian software assumes. This
project builds the Laplace marginal for that case and tests whether it pays:

* does marginalising the funnel between `(α, ℓ)` and `z` help NUTS?
* is the Gaussian conditional `z | y, θ` good enough, especially at low counts?
  (Checked with Pareto-k̂ on the Laplace Gaussian as an importance proposal.)
* is Gauss–Newton (`JᵀDJ`) close to the exact Hessian at the mode?

## What's here

| file | contents |
|---|---|
| [`src/latents.jl`](src/latents.jl) | `ExactGP` (Matérn-3/2 on the daily grid, `L = α chol(C_ℓ)`) and `HSGP` (EpiNow2's Hilbert-space approximation) as linear maps `f = L_θ z`; a Cholesky with a forward-mode rule that skips zero partials |
| [`src/model.jl`](src/model.jl) | `RenewalData`, the Turing model `renewal_gp`, `simulate`, `load_epinow2`. The renewal and delay are [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) `Recurrence` / `Convolution` operators |
| [`src/laplace.jl`](src/laplace.jl) | `LaplaceMarginal`: Gauss–Newton mode solver, `ẑ(θ)` as an [ImplicitDifferentiation.jl](https://github.com/JuliaDecisionFocusedLearning/ImplicitDifferentiation.jl) `ImplicitFunction`, the log marginal with an `:exact` or `:gauss_newton` log-det, and the LogDensityProblems interface (first order) |
| [`src/tangent.jl`](src/tangent.jl) | `TangentLaplaceMarginal`: the same Gauss–Newton Laplace marginal with analytic derivatives. The tangent-linear renewal (itself a `Recurrence`) gives the Jacobian, and the implicit-function solve uses the Gauss–Newton Cholesky with iterative refinement |
| [`src/exact.jl`](src/exact.jl) | `ExactTangentLaplaceMarginal`: the exact-Hessian Laplace marginal. The exact precision comes from the tangent renewal plus one adjoint renewal, and the gradient follows TMB's recipe (one Mooncake reverse sweep for the log-det) |
| [`src/fits.jl`](src/fits.jl) | `fit_joint` (Turing NUTS, Mooncake), `fit_laplace` (AdvancedHMC NUTS on `LaplaceMarginal` or `TangentLaplaceMarginal`), `fit_mld` (AdvancedHMC NUTS on [MarginalLogDensities.jl](https://github.com/ElOceanografo/MarginalLogDensities.jl)'s marginal with finite differences) |
| [`src/diagnostics.jl`](src/diagnostics.jl) | `pareto_khat`, `hessian_check`, `cost_table` |
| [`scripts/laplace-vs-joint.jl`](scripts/laplace-vs-joint.jl) | the Literate walkthrough: checks, fits on three datasets, figures |
| [`data/`](data/) | EpiNow2 `example_confirmed` and the GI / delay pmfs from `RenewalBirch/`, exported by `export_epinow2.R` |
| [`test/runtests.jl`](test/runtests.jl) | consistency tests (below) |

### How the gradient works

`ẑ(θ) = argmax_z log p(y, z, θ)` is an `ImplicitFunction` whose conditions are
`∇_z log p = 0`. Under ForwardDiff, ImplicitDifferentiation returns `ẑ` as
duals carrying `dẑ/dθ = −(∇²_z log p)⁻¹ ∇_θ∇_z log p`. The rest,

```
log q(y, θ) = log p(y, ẑ, θ) + (m/2) log 2π − ½ log det(−∇²_z log p(y, ẑ, θ)),
```

is ordinary code, differentiated with nested ForwardDiff. That gives the
exact gradient, including the log-det's dependence on `ẑ(θ)`, which an
envelope-theorem shortcut would miss.

This is the gradient TMB computes (Kristensen et al. 2016, §4.1, eqs. 7–8).
Writing `h(z, θ) = −log p + ½ log det H`, the derivative of `h(ẑ(θ), θ)` is
`h_θ − h_z H⁻¹ ∂²_{zθ}(−log p)`. The log-det's own derivative is
`½ tr(H⁻¹ ∂H)`. TMB evaluates both in reverse mode, using a sparse Cholesky
and the inverse-subset algorithm, at no more than about 4× the cost of the
Laplace value. The `h_z H⁻¹ …` term is not a detail. On the EpiNow2 model,
dropping it turns the `log R₀` component of the gradient from 0.28 into −134.

MarginalLogDensities.jl computes the same `log q` (the tests check agreement
to 1e-10). The released version cannot be differentiated by AD, so its
Turing docs sample it with finite differences, which is what `fit_mld` does.

### The tangent-linear version

That generic route forms the full m × m exact Hessian on every gradient
(ImplicitDifferentiation's `A`) and gets every Jacobian by nested AD.
`TangentLaplaceMarginal` uses the structure of the renewal instead.

* **Jacobian from the tangent-linear renewal.** A perturbation of the latent
  satisfies `dIₜ = Rₜ Σₛ gₛ dIₜ₋ₛ + Iₜ dfₜ`. That is a ComposableRecurrences
  `Recurrence` with gain `R` and input `I .* df`, followed by the same delay
  `Convolution`. Running it with one stratum per column of `L_θ` gives
  `J = ∂log μ/∂z` exactly in one call. The score, the gradient `Jᵀs − z` and
  the Gauss–Newton precision `I + JᵀDJ` then need no AD.
* **Implicit derivative without a dense exact Hessian.** `P_ex dẑ = ∂_θ∇_zF dθ`
  is solved with the Gauss–Newton Cholesky (already factorised by the mode
  solver), plus iterative refinement. Each refinement residual is one exact
  Hessian–matrix product: width-p duals through the analytic gradient. The
  residual falls about 100× per step, so about three steps reach 1e-8.
* **Forward mode in θ.** The log-det term's θ-derivative, including its
  dependence through `ẑ(θ)`, comes from the same width-p duals pushed through
  the tangent-linear Jacobian. Dual `JᵀDJ` products are split into BLAS
  calls. With p = 5 hyperparameters and m = 25–130 latents, forward mode in θ
  is the right direction. A reverse-mode adjoint would pay off if p grew,
  e.g. with uncertain delays or day-of-week effects.

It returns the same value as `LaplaceMarginal(...; hessian = :gauss_newton)`
to round-off and the same gradient to ~1e-8, about 3× faster for HSGP and
about 12× faster for the daily GP (see Findings).

### The exact log-det, TMB-style

`ExactTangentLaplaceMarginal` keeps the exact Hessian. It gets it, and its
gradient, without nested AD.

* **Exact precision from one adjoint pass.** With `w = s ./ μ`,
  `P = I + Jᵀ diag(D + s) J − M`, where `M = Σₜ wₜ ∇²μₜ`. The second-order
  tangent of the renewal is again a `Recurrence` with gain `R`, driven by
  `qₜ = bₜ dIₜ[a] + aₜ dIₜ[b] − Iₜ aₜ bₜ` for latent directions `a` and `b`.
  `M` only needs `w ⋅ d²μ`, which is linear in `q`. So one backward pass
  `λ = (renewal ∘ delay)ᵀ w` gives every entry at once:
  `M = Lᵀ Λ dI + dIᵀ Λ L − Lᵀ diag(λ ⊙ I) L`, with `Λ = diag(λ)`.
  That costs a few `n × m` products: no `m²`-wide tangents and no AD.
* **Gradient by the TMB recipe.**
  * The log-det's derivative `½ tr(P⁻¹ ∂P)` is the gradient of
    `½⟨S, P(z, θ)⟩` with `S = P⁻¹` fixed. One Mooncake reverse sweep through
    the code above gives it for all of `(z, θ)`.
  * One solve `λ_z = P⁻¹ ∂_z φ`, then forward mode in θ of
    `log p(θ) + F − λ_zᵀ ∇_z F` at fixed `ẑ`, adds the explicit and
    mode-dependence terms.
  * One factorisation of `P` serves the value, `S` and the solve, so the
    iterative refinement of the Gauss–Newton version is not needed.
* **Where `P` is not positive definite,** which only happens far from the
  posterior, it uses `log|det P|` via LU, as `LaplaceMarginal(:exact)` and
  MarginalLogDensities do.

It matches `LaplaceMarginal(...; hessian = :exact)` in value to round-off and
in gradient to ~5e-8. A value and gradient costs about 1.5× the Gauss–Newton
tangent target, and 16× (HSGP) to 140× (daily GP) less than the nested-AD
exact route (see Findings).

## Running

```bash
cd LaplaceLatents
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
julia --project=. -t 4 scripts/laplace-vs-joint.jl
```

The script caches fits in `output/` (git-ignored). `LAPLACE_REFIT=true` reruns
them and `LAPLACE_QUICK=true` does a smoke run with tiny chains. To render it
to markdown:

```bash
julia --project=. -e 'using Literate; Literate.markdown("scripts/laplace-vs-joint.jl", "scripts"; execute = false, flavor = Literate.CommonMarkFlavor())'
```

To regenerate the EpiNow2 data (needs R with EpiNow2):

```bash
Rscript data/export_epinow2.R
```

## Checks (test/runtests.jl)

* the ComposableRecurrences renewal + delay matches a hand-written loop;
* the Cholesky forward rule matches ForwardDiff's generic Cholesky in
  gradient and Hessian;
* the HSGP covariance approximates the exact GP's away from the boundary;
* our log joint equals DynamicPPL's `getlogjoint_internal` of the Turing model;
* our Laplace marginal equals MarginalLogDensities' (`atol = 1e-6`; in
  practice ~1e-10);
* the ImplicitDifferentiation gradient matches central finite differences, for
  both the exact and the Gauss–Newton log-det;
* the tangent-linear Jacobian matches ForwardDiff, and `TangentLaplaceMarginal`
  matches the ImplicitDifferentiation Gauss–Newton marginal in value and
  gradient;
* the adjoint renewal is the transpose of the tangent map (dot-product
  test), the exact precision from it matches nested ForwardDiff, and
  `ExactTangentLaplaceMarginal` matches the ImplicitDifferentiation exact
  marginal in value and gradient;
* the mode satisfies the conditions, and Pareto-k̂ is below 0.7 at a
  high-count θ.

## Findings

From the full run of `scripts/laplace-vs-joint.jl`: 2 chains × (400 warm-up +
400 draws), 1 × (100 + 100) for MarginalLogDensities, on 4 threads of an
Apple-silicon laptop. Tables are in [`results/`](results/) and figures in
[`figures/`](figures/).

**The Laplace marginals are right** ([`results/checks.csv`](results/checks.csv)):

* ours agrees with MarginalLogDensities' to ~1e-8 or better;
* the ImplicitDifferentiation gradient matches central finite differences
  to ~1e-6;
* the Gauss–Newton tangent gradient matches the ImplicitDifferentiation
  Gauss–Newton gradient to ~5e-9;
* the TMB target matches the ImplicitDifferentiation exact target to ~5e-12
  in value and ~5e-8 in gradient.

Cost of one value and gradient at one θ on the high-count data:

| target | log-det | HSGP (m = 25) | daily GP (m = 100) |
|---|---|---|---|
| Laplace + IFT | exact | 20 ms | 810 ms |
| **Laplace + TMB** | exact | **1.3 ms** | **6.0 ms** |
| Laplace-GN + IFT | Gauss–Newton | 2.3 ms | 45 ms |
| **Laplace-GN + tangent** | Gauss–Newton | **0.78 ms** | **3.9 ms** |
| MarginalLogDensities, value only | exact | 2.6 ms | 770 ms |

* The exact log-det through the tangent and adjoint renewals costs about
  1.5× the Gauss–Newton tangent target. It is 16× (HSGP) and 140× (daily
  GP) cheaper than the nested-AD exact route.
* The Gauss–Newton tangent target is 3× (HSGP) and 12× (daily GP) faster
  than ImplicitDifferentiation.
* Finite differences need 10 values per gradient, so MarginalLogDensities
  pays about 10× its value cost.

**Marginalising removes the funnel.** Joint NUTS needs about 2⁹ leapfrog steps
per draw on the synthetic data. On the EpiNow2 data it needs about 2¹⁰, which
means it hits the maximum tree depth on most draws. It also has a few
divergences (up to 9 per fit). Every Laplace fit needs 6–10 steps per draw and
has at most one divergence.

**Both tangent targets win on ESS per second**
([`results/cost.csv`](results/cost.csv), min bulk ESS / wall time; the
multiple of joint NUTS in brackets):

| data | HSGP joint | HSGP GN tangent | HSGP TMB (exact) | daily joint | daily GP GN tangent | daily GP TMB (exact) |
|---|---|---|---|---|---|---|
| synthetic, high | 5.1 | **31** (6×) | 19 (4×) | 1.0 | **6.7** (6×) | 4.5 (4×) |
| synthetic, low | 8.9 | **38** (4×) | 25 (3×) | 0.43 | **6.8** (16×) | 6.2 (14×) |
| EpiNow2 | 4.1 | **17** (4×) | 13 (3×) | 0.48 | 2.7 (5.6×) | **3.1** (6.5×) |

* **Exact costs little.** The TMB target reaches 60–115% of the Gauss–Newton
  target's ESS per second, so the exact Laplace marginal is affordable even
  for the daily GP.
* **The daily GP gains most.** It is the most natural latent, and the one
  EpiNow2 approximates with HSGP to keep joint sampling affordable.
* **Treat the multiples as approximate.** The joint fits ran in an earlier
  session than the tangent fits, possibly while the machine was busier.
  Leapfrog counts don't depend on load, and they differ by 50–150×.

**Generic AD on the Laplace marginal does not pay.** "Laplace + IFT" uses the
exact Hessian through ImplicitDifferentiation and nested ForwardDiff. It takes
the same few steps per draw, but each gradient costs ~20 ms for HSGP, so it is
*slower* than joint NUTS (0.9–2.2 ESS/s). For the daily GP it costs ~0.8 s per
gradient, so it was not run.

MarginalLogDensities with finite differences is worse again: 0.01–0.16 ESS/s
from one 100-draw chain.

* At high counts and on EpiNow2 it roughly finds the posterior.
* At low counts it fails: R̂ is 1.7, there are 64 divergences, and the
  hyperparameter marginals are bimodal, with spikes away from the other fits.
* Finite-difference noise through an inner optimiser is not a gradient NUTS
  can use.

Exact gradients are what make the marginal worth sampling, and exploiting the
renewal structure is what makes them cheap.

**The Gaussian conditional holds up, with a caveat at low counts**
([`results/khat.csv`](results/khat.csv), [`figures/khat.png`](figures/khat.png)):

* High counts and EpiNow2: median Pareto k̂ is 0.21–0.27, and no θ exceeds
  0.6.
* Low counts (single-digit reports early on): median k̂ is 0.35–0.41. 0–2 of
  50 posterior θ per fit reach k̂ ≈ 0.7–0.77. The exact and Gauss–Newton
  Gaussians behave the same.
* The maximum is the noisy part: with other importance-sampling seeds the
  same single θ has given anything from 0.68 to 1.0. The medians move by
  ~0.03.
* The importance-sampling correction to `log q` has a median within 0.01
  nats.

So the Laplace marginal is accurate where the posterior mass is. Very sparse
data are where a correction would first be needed, such as importance
weighting the θ draws or a higher-order Laplace.

**The exact Hessian is positive definite, and Gauss–Newton is close to it**
([`results/hessian.csv`](results/hessian.csv)):

* At the posterior median θ, the smallest eigenvalue of the exact negative
  Hessian is ≈ 1, i.e. the prior's. The renewal's non-log-concave term never
  makes it indefinite.
* The relative gap to `I + JᵀDJ` is 2–6e-5, and it moves `log q` by
  0.002–0.012 nats.

Gauss–Newton is a sound approximation. With the TMB target, the exact
log-det is cheap enough that there is little reason to approximate.

**Posteriors agree.** The Rₜ ribbons and hyperparameter marginals of the joint
and all Laplace fits overlap on all three datasets, for both latents
([`figures/Rt.png`](figures/Rt.png),
[`figures/hyperparameters.png`](figures/hyperparameters.png)). The synthetic
fits cover the true values, except that all of them smooth over the short
dip in Rₜ around day 35. The MarginalLogDensities fit is the only one that
departs, and only at low counts.

## Limitations of this first pass

* No day-of-week effect and no right-truncation of recent reports, both of
  which EpiNow2 has. Both are deterministic in `θ` or extra hyperparameters,
  so they slot into `expected_reports` without changing the Laplace machinery.
* The delay and generation interval are fixed. Uncertain delays add
  hyperparameters outside the latent Gaussian block, which suits this
  approach (more `θ`, same `z`) but makes finite differences costlier.
* The nested-ForwardDiff exact target (`LaplaceMarginal(:exact)`) is too
  slow for the daily GP, so the daily GP runs with the Gauss–Newton tangent
  target and the TMB exact target only.
* The "Laplace + IFT" fits are cached from before the mode search gained
  its restart from `z = 0`. That only changes what happens when a warm start
  fails, and those fits had at most one divergence, so they were not rerun.
* The joint and Laplace fits run 2 chains of 400 + 400, and the
  MarginalLogDensities fit one chain of 100 + 100, to keep the script to
  tens of minutes. Read the ESS figures in that light.

## Next steps

* **A hand-written reverse sweep.** The TMB target's gradient costs about 9×
  its value, against TMB's bound of ≤ 4×. Most of it is the generic Mooncake
  sweep through `½⟨S, P(z, θ)⟩`. Writing that sweep by hand, as the adjoint
  of the tangent and adjoint renewals, should close most of the gap. TMB's
  sparse inverse-subset saving does not apply, because the renewal makes `P`
  dense.
* **Many hyperparameters.** The TMB target's log-det term is already
  reverse mode, but its explicit term, and the whole Gauss–Newton tangent
  target, are forward mode in θ, so their cost grows with p. With uncertain
  delays, day-of-week effects or many strata, that term should move to
  reverse mode too.
* **Upstream.** Offer gradients to MarginalLogDensities.jl, which tracks
  them in [issue #34](https://github.com/ElOceanografo/MarginalLogDensities.jl/issues/34):
  TMB's gradient, exposed as `LogDensityOrder{1}`, a ForwardDiff `Dual`
  method and a ChainRules `rrule`.
  * Its generic `optimize_marginal!` also needs a fix: with current
    Optimization.jl it either throws or ignores `v`.
  * Our fits are unaffected by that bug, because DynamicPPL's extension
    overrides the method.

## References

* Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for
  Machine Learning*, ch. 3. MIT Press.
* Kristensen, K., Nielsen, A., Berg, C. W., Skaug, H. and Bell, B. M. (2016).
  TMB: Automatic differentiation and Laplace approximation. *Journal of
  Statistical Software* 70(5), 1–21.
  [doi:10.18637/jss.v070.i05](https://doi.org/10.18637/jss.v070.i05)
