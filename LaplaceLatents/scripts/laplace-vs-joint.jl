#src using Pkg
#src Pkg.activate(joinpath(@__DIR__, ".."))

using LaplaceLatents
using LaplaceLatents: laplace_mode
using CSV, DataFrames, Distributions, LinearAlgebra, Markdown, Random, Serialization, Statistics
using FiniteDiff, ForwardDiff, LogDensityProblems
using MCMCChains: Chains
using StatsPlots

md"""
# Laplace-marginalised GP renewal models

EpiNow2-style models put a Gaussian process on ``\log R_t`` and push it through
a renewal equation and a reporting delay:

```math
\log R_t = \log R_0 + f_t, \quad f = L_\theta z, \quad z \sim \mathcal{N}(0, I), \qquad
I_t = R_t \sum_{s \ge 1} g_s I_{t-s}, \qquad
\mu_t = \sum_{d \ge 0} \xi_d I_{t-d}, \qquad
y_t \sim \mathrm{NegBin}(\mu_t, \phi).
```

NUTS over ``(\theta, z)`` jointly has to cope with the funnel between the GP
hyperparameters ``\theta = (\alpha, \ell, \dots)`` and the weights ``z``. The
classic alternative (Rasmussen & Williams, ch. 3) integrates ``z`` out with a
Laplace approximation and samples ``\theta`` alone:

```math
\log q(y, \theta) = \log p(y, \hat z, \theta) + \tfrac{m}{2}\log 2\pi
  - \tfrac12 \log\det\big(-\nabla^2_z \log p(y, \hat z, \theta)\big),
\qquad \hat z(\theta) = \arg\max_z \log p(y, z, \theta).
```

Here each ``y_t`` depends on every earlier ``f_s`` through the renewal, so the
likelihood Hessian is dense and need not be log-concave. Rasmussen & Williams'
algorithm assumes it is diagonal, so it does not apply as written. Instead:

* the renewal and delay are [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl)
  `Recurrence` and `Convolution` operators;
* ``\hat z(\theta)`` is an [ImplicitDifferentiation.jl](https://github.com/JuliaDecisionFocusedLearning/ImplicitDifferentiation.jl)
  `ImplicitFunction` (a Gauss–Newton solver, with ``\nabla_z \log p = 0`` as
  the conditions), so ForwardDiff gives the *exact* gradient of ``\log q``,
  including the log-det term's dependence on ``\hat z(\theta)``. This is the
  gradient TMB computes in reverse mode ([Kristensen et al. 2016](https://doi.org/10.18637/jss.v070.i05),
  §4.1, eqs. 7–8), here obtained by forward mode through the implicit function;
* a faster version of the same target (`TangentLaplaceMarginal`) gets the
  Jacobian analytically. A perturbation of the latent satisfies
  ``dI_t = R_t \sum_s g_s dI_{t-s} + I_t\, df_t``, which is itself a
  `Recurrence`, so one call with a stratum per direction gives
  ``J = \partial \log\mu / \partial z`` exactly. The implicit derivative of
  ``\hat z`` is then solved with the Gauss–Newton Cholesky plus iterative
  refinement against exact Hessian–matrix products, so no dense exact
  Hessian is ever formed;
* the result is checked against [MarginalLogDensities.jl](https://github.com/ElOceanografo/MarginalLogDensities.jl)'s
  Laplace marginal of the same Turing model. The released version of that
  marginal cannot be differentiated by AD, so sampling from it uses finite
  differences.

We compare these samplers on two latent GPs:

| latent | sampler | gradient |
|---|---|---|
| HSGP (M = 25, EpiNow2's default) | joint NUTS over ``(\theta, z)`` | Mooncake |
| HSGP | NUTS over ``\theta`` on the exact-Hessian Laplace marginal | ImplicitDifferentiation + nested ForwardDiff |
| HSGP | NUTS over ``\theta`` on the Gauss–Newton Laplace marginal | tangent-linear renewal + ForwardDiff over ``\theta`` |
| HSGP | NUTS over ``\theta`` on the exact-Hessian Laplace marginal | tangent + adjoint renewals, TMB recipe (Mooncake sweep) |
| HSGP | NUTS over ``\theta`` on MarginalLogDensities' marginal | finite differences |
| daily GP (Matérn-3/2, one weight per day) | joint NUTS | Mooncake |
| daily GP | NUTS over ``\theta`` on the Gauss–Newton Laplace marginal | tangent-linear renewal + ForwardDiff over ``\theta`` |
| daily GP | NUTS over ``\theta`` on the exact-Hessian Laplace marginal | tangent + adjoint renewals, TMB recipe (Mooncake sweep) |

Once ``z`` is integrated out there is no funnel left for the sampler, so the
daily GP's dimension only affects the cost of the Hessian.
"""

const ROOT = joinpath(@__DIR__, "..")
const FIGDIR = mkpath(joinpath(ROOT, "figures"))
const RESDIR = mkpath(joinpath(ROOT, "results"))
const OUTDIR = mkpath(joinpath(ROOT, "output"))
const QUICK = get(ENV, "LAPLACE_QUICK", "false") == "true"
const REFIT = get(ENV, "LAPLACE_REFIT", "false") == "true"

## Print a table (for script runs) and save it to `results/` (full runs only).
function report(name, tab)
    println("\n== $name")
    show(stdout, MIME("text/plain"), tab; allcols = true)
    println()
    QUICK || CSV.write(joinpath(RESDIR, "$name.csv"), tab)
    return tab
end

cfg = QUICK ?
    (n_samples = 20, n_adapts = 20, nchains = 2, mld_samples = 10, nrt = 20, nkhat = 5, ndraws = 200) :
    (n_samples = 400, n_adapts = 400, nchains = 2, mld_samples = 100, nrt = 200, nkhat = 50, ndraws = 2000)

rng = Xoshiro(20261201)

md"""
## Data

EpiNow2's `example_confirmed` series, with the generation interval and delay
used in `RenewalBirch/`, exported by `data/export_epinow2.R`. We also
simulate from the model itself: one draw of the daily GP with known
hyperparameters (``\alpha = 0.25``, ``\ell = 20`` days,
``R_0 = 1.2``, ``\phi = 20``) drives the renewal, once seeded at
``I_0 = 100`` (hundreds to thousands of reports a day) and once at
``I_0 = 3`` (single digits to about a hundred). Both use the same ``R_t``
path, so every hyperparameter has a true value to recover. The low-count
case is where the Gaussian conditional is most at risk.
"""

d_epi, dates = load_epinow2(joinpath(ROOT, "data"))
gi, delay = d_epi.gi, d_epi.delay

n_syn = 100
z_true = randn(Xoshiro(19), n_syn)
truth_high = (α = 0.25, ℓ = 20.0, logR0 = log(1.2), inv_sqrt_ϕ = 1 / sqrt(20.0), logI0 = log(100.0))
truth_low = merge(truth_high, (logI0 = log(3.0),))
sim_high = simulate(rng, gi, delay, ExactGP(n_syn), truth_high; z = z_true)
sim_low = simulate(rng, gi, delay, ExactGP(n_syn), truth_low; z = z_true)

datasets = [
    (
        name = "synthetic_high", label = "Synthetic, high counts",
        d = RenewalData(sim_high.y, gi, delay), Rt = sim_high.R, truth = truth_high,
    ),
    (
        name = "synthetic_low", label = "Synthetic, low counts",
        d = RenewalData(sim_low.y, gi, delay), Rt = sim_low.R, truth = truth_low,
    ),
    (name = "epinow2", label = "EpiNow2 example_confirmed", d = d_epi, Rt = nothing, truth = nothing),
]

plot(
    [
        scatter(
                ds.d.y; title = ds.label, xlabel = "Day", ylabel = "Reports",
                legend = false, ms = 2, yscale = ds.name == "synthetic_high" ? :log10 : :identity
            ) for ds in datasets
    ]...;
    layout = (1, 3), size = (1100, 300), margin = 4Plots.mm
)
savefig(joinpath(FIGDIR, "data.png"))

md"""
## Checking the Laplace marginal before sampling

At one ``\theta`` for each latent, on the high-count data, we compare our
Laplace marginal with MarginalLogDensities.jl's and the ImplicitDifferentiation
gradient with central finite differences. We also time one gradient
evaluation of each target.
"""

function timed(f; reps = 5)
    f()
    return minimum(@elapsed(f()) for _ in 1:reps)
end

θ_check = [log(0.15), log(20.0), log(1.2), log(0.2), log(100.0)]
d_check = datasets[1].d
check_rows = map((HSGP(n_syn; M = 25), ExactGP(n_syn))) do latent
    t = LaplaceMarginal(d_check, latent; hessian = :exact)
    tgn = LaplaceMarginal(d_check, latent; hessian = :gauss_newton)
    ttl = TangentLaplaceMarginal(d_check, latent)
    gtl = last(LogDensityProblems.logdensity_and_gradient(ttl, θ_check))
    tex = ExactTangentLaplaceMarginal(d_check, latent)
    vtmb, gtmb = tmb_value_and_gradient(tex, θ_check)
    ggn = ForwardDiff.gradient(x -> logmarginal(tgn, x), θ_check)
    mld = marginal_logdensity(d_check, latent)
    g = ForwardDiff.gradient(x -> logmarginal(t, x), θ_check)
    gfd = FiniteDiff.finite_difference_gradient(x -> logmarginal(t, x), θ_check, Val(:central))
    (;
        latent = string(nameof(typeof(latent))),
        logq_minus_mld = logmarginal(t, θ_check) - mld(θ_check),
        grad_rel_err = maximum(abs.(g .- gfd) ./ abs.(gfd)),
        gn_minus_exact_logq = logmarginal(tgn, θ_check) - logmarginal(t, θ_check),
        tangent_vs_implicit_grad = maximum(abs.(gtl .- ggn) ./ abs.(ggn)),
        tmb_vs_implicit_logq = vtmb - logmarginal(t, θ_check),
        tmb_vs_implicit_grad = maximum(abs.(gtmb .- g) ./ abs.(g)),
        ms_laplace_exact = 1000 * timed(() -> LogDensityProblems.logdensity_and_gradient(t, θ_check)),
        ms_laplace_gn = 1000 * timed(() -> LogDensityProblems.logdensity_and_gradient(tgn, θ_check)),
        ms_tangent_gn = 1000 * timed(() -> LogDensityProblems.logdensity_and_gradient(ttl, θ_check)),
        ms_tmb_exact = 1000 * timed(() -> LogDensityProblems.logdensity_and_gradient(tex, θ_check)),
        ms_mld_value = 1000 * timed(() -> mld(θ_check)),
    )
end
check_table = report("checks", DataFrame(collect(check_rows)))

md"""
The marginals agree to round-off and the gradients to finite-difference
accuracy. The Gauss–Newton log-det (``I + J^\top D J``, which drops the
second derivatives of ``\log \mu``) moves ``\log q`` by a few hundredths of a
nat. For the daily GP, the exact Hessian under nested ForwardDiff costs
about a second per gradient. The tangent-linear target gives the same
Gauss–Newton gradient several times faster than ImplicitDifferentiation.

The TMB target (`ExactTangentLaplaceMarginal`) gives the *exact-Hessian*
marginal and its gradient for little more than the Gauss–Newton cost:

* the exact precision comes from the first-order tangent plus one adjoint
  renewal;
* the log-det's derivative comes from one reverse sweep (TMB §4.1);
* one Cholesky serves the value, ``P^{-1}`` and the implicit-function solve.

MarginalLogDensities' finite-difference gradient costs about ``2 \times 5``
evaluations of the value.
"""

md"""
## Fitting

For each dataset we run the eight samplers. Each fit is cached in `output/`;
set `LAPLACE_REFIT=true` to rerun them, or `LAPLACE_QUICK=true` for a quick
smoke run with tiny chains. Chains run on threads when Julia starts with
`-t`.
"""

function fit_dataset(rng, ds)
    n = length(ds.d)
    hsgp, exact = HSGP(n; M = 25), ExactGP(n)
    (; n_samples, n_adapts, nchains, nrt) = cfg
    specs = [
        ("joint_hsgp", "HSGP", () -> fit_joint(rng, ds.d, hsgp; n_samples, n_adapts, nchains, nrt)),
        ("laplace_hsgp", "HSGP", () -> fit_laplace(rng, ds.d, hsgp; hessian = :exact, n_samples, n_adapts, nchains, nrt)),
        ("tangent_hsgp", "HSGP", () -> fit_laplace(rng, ds.d, hsgp; target = :tangent, n_samples, n_adapts, nchains, nrt)),
        ("exact_hsgp", "HSGP", () -> fit_laplace(rng, ds.d, hsgp; target = :exact, n_samples, n_adapts, nchains, nrt)),
        (
            "mld_hsgp", "HSGP", () -> fit_mld(
                rng, ds.d, hsgp; n_samples = cfg.mld_samples, n_adapts = cfg.mld_samples, nchains = 1, nrt
            ),
        ),
        ("joint_daily", "Daily GP", () -> fit_joint(rng, ds.d, exact; n_samples, n_adapts, nchains, nrt)),
        ("tangent_daily", "Daily GP", () -> fit_laplace(rng, ds.d, exact; target = :tangent, n_samples, n_adapts, nchains, nrt)),
        ("exact_daily", "Daily GP", () -> fit_laplace(rng, ds.d, exact; target = :exact, n_samples, n_adapts, nchains, nrt)),
    ]
    return map(specs) do (key, lat, fit)
        path = joinpath(OUTDIR, "fit_$(ds.name)_$(key)$(QUICK ? "_quick" : "").jls")
        f = if !REFIT && isfile(path)
            deserialize(path)
        else
            @info "$(ds.name): $key"
            r = fit()
            serialize(path, r)
            r
        end
        lat => f
    end
end

results = Dict(ds.name => fit_dataset(rng, ds) for ds in datasets)

md"""
## Cost

Wall time, the smallest bulk and tail ESS over the five hyperparameters, bulk
ESS per second, the worst ``\hat R``, divergences and total leapfrog steps.
MarginalLogDensities runs one short chain, so its ``\hat R`` is
within-chain only.
"""

cost = reduce(
    vcat, map(datasets) do ds
        fits = results[ds.name]
        tab = cost_table(last.(fits))
        insertcols!(tab, 1, :data => ds.name, :latent => first.(fits))
        tab
    end
)
report("cost", cost)

md"""
## Posterior ``R_t``

Medians and 90% intervals. The Laplace fits draw ``z \sim \mathcal{N}(\hat z,
P^{-1})`` at each thinned ``\theta`` draw.
"""

const COLORS = Dict(
    "Joint NUTS" => :black, "Laplace + IFT" => :dodgerblue,
    "Laplace-GN + IFT" => :dodgerblue, "Laplace-GN + tangent" => :seagreen,
    "Laplace + TMB" => :purple,
    "MLD + FiniteDiff" => :darkorange
)

function Rt_panel(ds, latent)
    p = plot(;
        title = "$(ds.label) — $latent", xlabel = "Day", ylabel = "Rₜ",
        legend = :topright, ylims = (0.3, 2.2)
    )
    for (lat, f) in results[ds.name]
        lat == latent || continue
        q = Rt_summary(f)
        c = COLORS[f.method]
        plot!(
            p, q[2, :]; ribbon = (q[2, :] .- q[1, :], q[3, :] .- q[2, :]),
            color = c, fillcolor = c, fillalpha = 0.15, lw = 2, label = f.method,
            ls = f.method == "MLD + FiniteDiff" ? :dash : :solid
        )
    end
    isnothing(ds.Rt) || plot!(p, ds.Rt; color = :red, ls = :dot, lw = 2, label = "True Rₜ")
    hline!(p, [1.0]; color = :grey, ls = :dash, label = false)
    return p
end

plot(
    [Rt_panel(ds, lat) for ds in datasets for lat in ("HSGP", "Daily GP")]...;
    layout = (3, 2), size = (1100, 950), margin = 4Plots.mm, legendfontsize = 7
)
savefig(joinpath(FIGDIR, "Rt.png"))

md"""
## Hyperparameter posteriors

Solid lines are HSGP fits and dashed lines daily-GP fits. For the synthetic
data, the red vertical line is the true value. The data were simulated from
the daily GP, so the HSGP fits are slightly misspecified.
"""

const ROW_LABELS = Dict(
    "synthetic_high" => "Synthetic, high counts", "synthetic_low" => "Synthetic, low counts",
    "epinow2" => "EpiNow2 example",
)
const PAR_LABELS = Dict(:α => "α", :ℓ => "ℓ (days)", :logR0 => "log R₀", :inv_sqrt_ϕ => "1/√ϕ", :logI0 => "log I₀")

function hyper_panel(ds, par)
    p = plot(;
        title = PAR_LABELS[par], legend = false, yticks = false, titlefontsize = 10,
        ylabel = par === first(HYPER_NAMES) ? ROW_LABELS[ds.name] : "", guidefontsize = 10
    )
    for (lat, f) in results[ds.name]
        x = vec(Array(f.hyper[par]))
        density!(
            p, x; color = COLORS[f.method], lw = 2,
            ls = lat == "HSGP" ? :solid : :dash,
            label = "$(f.method) ($lat)"
        )
    end
    isnothing(ds.truth) || vline!(p, [getfield(ds.truth, par)]; color = :red, lw = 2, label = "True value")
    return p
end

## One shared legend, in its own panel to the right of the grid.
function legend_panel(fits)
    p = plot(; framestyle = :none, grid = false, legend = (-0.15, 0.62), legendfontsize = 8)
    for (lat, f) in fits
        plot!(
            p, [NaN], [NaN]; color = COLORS[f.method], lw = 2,
            ls = lat == "HSGP" ? :solid : :dash, label = "$(f.method) ($lat)"
        )
    end
    plot!(p, [NaN], [NaN]; color = :red, lw = 2, label = "True value")
    return p
end

plot(
    [hyper_panel(ds, par) for ds in datasets for par in HYPER_NAMES]...,
    legend_panel(results[first(datasets).name]);
    layout = @layout([grid(3, 5) a{0.15w}]), size = (1500, 750),
    margin = 3Plots.mm, left_margin = 8Plots.mm
)
savefig(joinpath(FIGDIR, "hyperparameters.png"))

md"""
## Is the Gaussian conditional good enough?

At thinned posterior draws of ``\theta`` from each Laplace fit we importance
sample ``z`` from the Laplace Gaussian and compute the PSIS Pareto ``\hat k``
of ``p(y, z \mid \theta) / q(z)``. Values below 0.5 mean the Gaussian is a
good proposal and below 0.7 a usable one; above 0.7 the Laplace conditional is
missing real posterior mass. ``\Delta \log m`` is the importance-sampling
estimate of the log marginal minus the Laplace one, so it measures the bias
in ``\log q(y, \theta)`` itself.
"""

function khat_draws(rng, ds, latent, f; hessian)
    t = LaplaceMarginal(ds.d, latent; hessian)
    draws = reduce(vcat, [pack_hyper(unpack_hyper_constrained(r))' for r in eachrow(Array(f.hyper))])
    idx = unique(round.(Int, range(1, size(draws, 1); length = cfg.nkhat)))
    return map(i -> pareto_khat(rng, t, draws[i, :]; ndraws = cfg.ndraws), idx)
end

## Constrained hyperparameter rows back to the NamedTuple `pack_hyper` takes.
unpack_hyper_constrained(r) = NamedTuple{HYPER_NAMES}(Tuple(r))

## A fixed seed of its own, so k̂ does not depend on whether the fits above
## were run or loaded from cache.
rng_khat = Xoshiro(7)
khat = reduce(
    vcat, map(datasets) do ds
        n = length(ds.d)
        fits = results[ds.name]
        rows = DataFrame[]
        for (lat, f) in fits
            f.method in ("Laplace + IFT", "Laplace-GN + tangent", "Laplace + TMB") || continue
            latent = lat == "HSGP" ? HSGP(n; M = 25) : ExactGP(n)
            hessian = f.method == "Laplace-GN + tangent" ? :gauss_newton : :exact
            ks = khat_draws(rng_khat, ds, latent, f; hessian)
            push!(rows, DataFrame(data = ds.name, latent = lat, method = f.method, khat = getfield.(ks, :khat), Δlogml = getfield.(ks, :Δlogml)))
        end
        reduce(vcat, rows)
    end
)
khat_summary = combine(
    groupby(khat, [:data, :latent, :method]),
    :khat => median => :median_khat, :khat => maximum => :max_khat,
    :khat => (k -> mean(k .> 0.7)) => :frac_above_0_7,
    :Δlogml => median => :median_Δlogml,
)
report("khat", khat_summary)

@df khat groupedboxplot(
    :data, :khat; group = :latent .* " / " .* :method, ylabel = "Pareto k̂", legend = :outerright,
    size = (1000, 350), margin = 4Plots.mm
)
hline!([0.5]; color = :grey, ls = :dash, label = false)
hline!([0.7]; color = :red, ls = :dash, label = false)
savefig(joinpath(FIGDIR, "khat.png"))

md"""
## Exact vs Gauss–Newton Hessian

At the posterior median ``\theta`` of the Laplace fits we compare the exact
negative Hessian ``P`` of ``\log p(y, z \mid \theta)`` at the mode with its
Gauss–Newton form ``I + J^\top D J``. The table gives:

* the smallest eigenvalue of ``P`` (if it were negative, the exact Laplace
  Gaussian would not exist);
* the relative Frobenius gap between the two forms;
* the change in ``\log q`` from using one log-det instead of the other.
"""

hess = reduce(
    vcat, map(datasets) do ds
        n = length(ds.d)
        rows = map(filter(p -> last(p).method == "Laplace-GN + tangent", results[ds.name])) do (lat, f)
            latent = lat == "HSGP" ? HSGP(n; M = 25) : ExactGP(n)
            θ = pack_hyper(unpack_hyper_constrained(vec(median(Array(f.hyper); dims = 1))))
            hc = hessian_check(LaplaceMarginal(ds.d, latent), θ)
            (; data = ds.name, latent = lat, hc...)
        end
        DataFrame(collect(rows))
    end
)
report("hessian", hess)

md"""
## Findings

See the README for the discussion of the numbers this script produces.
"""

md"""
## References

* Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for
  Machine Learning*, ch. 3. MIT Press.
* Kristensen, K., Nielsen, A., Berg, C. W., Skaug, H. and Bell, B. M. (2016).
  TMB: Automatic differentiation and Laplace approximation. *Journal of
  Statistical Software* 70(5), 1–21. [doi:10.18637/jss.v070.i05](https://doi.org/10.18637/jss.v070.i05)
"""
