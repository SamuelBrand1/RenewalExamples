#=
Diagnostics for the Laplace fits:

  pareto_khat     importance sampling from the Laplace Gaussian for z | y, θ:
                  PSIS k̂ says whether that Gaussian is a good proposal
                  (k̂ < 0.5 good, 0.5–0.7 usable, > 0.7 unreliable)
  hessian_check   exact vs Gauss–Newton negative Hessian at the mode
  cost_table      wall time, ESS and ESS/s per fit
=#

"""
    pareto_khat(rng, t, θ; ndraws = 2000)

PSIS Pareto-k̂ of importance weights `p(y, z | θ) / q(z)` with
`q = N(ẑ, P⁻¹)` the Laplace Gaussian at unconstrained `θ`. Also returns the
IS estimate of the log marginal minus the Laplace one (`Δlogml`).
"""
function pareto_khat(rng::AbstractRNG, t::LaplaceMarginal, θ; ndraws = 2000)
    ẑ, P = laplace_gaussian(t, θ)
    isposdef(P) || ((ẑ, P) = laplace_gaussian(t, θ; hessian = :gauss_newton))
    C = cholesky(P)
    d = t.data
    h = unpack_hyper(θ)
    L = latent_factor(t.latent, h.α, h.ℓ)
    m = length(ẑ)
    half_logdetP = sum(log, diag(C.U))
    logw = map(1:ndraws) do _
        ε = randn(rng, m)
        z = ẑ .+ (C.U \ ε)
        logq = -sum(abs2, ε) / 2 + half_logdetP - m * log(2π) / 2
        logjoint_z(d, h, L, z) - logq
    end
    res = psis(logw)
    lml_is = logsumexp(logw) - log(ndraws)
    lml_laplace = logjoint_z(d, h, L, ẑ) + m * log(2π) / 2 - half_logdetP
    return (; khat = res.pareto_shape, Δlogml = lml_is - lml_laplace)
end

"""
    hessian_check(t, θ)

Compare the exact negative Hessian `P` of `log p(y, z | θ)` at the mode with
its Gauss–Newton form `I + JᵀDJ`: the smallest eigenvalue of `P` (negative
means the exact Laplace Gaussian does not exist), the relative Frobenius gap,
and the change in `log q` from swapping one log-det for the other.
"""
function hessian_check(t::LaplaceMarginal, θ)
    ẑ, Pex = laplace_gaussian(t, θ; hessian = :exact)
    _, Pgn = laplace_gaussian(t, θ; hessian = :gauss_newton)
    ld_ex, _ = logdet_pd(Pex)
    ld_gn, _ = logdet_pd(Pgn)
    return (;
        λmin_exact = eigmin(Pex),
        λmin_gn = eigmin(Pgn),
        rel_gap = norm(Pex - Pgn) / norm(Pex),
        Δlogq = (ld_ex - ld_gn) / 2,
    )
end

"""
    cost_table(fits)

Wall time, minimum bulk/tail ESS across hyperparameters, bulk ESS per
second, divergences and leapfrog steps for each [`FitResult`](@ref).
"""
function cost_table(fits)
    rows = map(fits) do f
        bulk = minimum(MCMCChains.ess(f.hyper; kind = :bulk).nt.ess)
        tail = minimum(MCMCChains.ess(f.hyper; kind = :tail).nt.ess)
        rh = maximum(MCMCChains.rhat(f.hyper).nt.rhat)
        (;
            method = f.method,
            seconds = round(f.seconds; digits = 1),
            min_ess_bulk = round(bulk; digits = 0),
            min_ess_tail = round(tail; digits = 0),
            ess_per_sec = round(bulk / f.seconds; sigdigits = 3),
            max_rhat = round(rh; digits = 3),
            divergences = f.ndivergent,
            leapfrog_steps = f.nleapfrog,
        )
    end
    return DataFrame(rows)
end

"""
    Rt_summary(f::FitResult; q = (0.05, 0.5, 0.95))

Pointwise quantiles of the `R_t` draws, as a `length(q) × n` matrix.
"""
Rt_summary(f::FitResult; q = (0.05, 0.5, 0.95)) =
    reduce(vcat, [mapslices(x -> quantile(x, qi), f.Rt; dims = 1) for qi in q])
