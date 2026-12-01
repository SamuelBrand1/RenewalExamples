#=
The three fits compared in this project:

  fit_joint    Turing NUTS over (θ, z)
  fit_mld      MarginalLogDensities Laplace marginal of the same Turing
               model, NUTS (AdvancedHMC) with finite-difference gradients
  fit_laplace  NUTS (AdvancedHMC) over the hyperparameters of a Laplace
               marginal: `LaplaceMarginal` (ImplicitDifferentiation
               gradients), `TangentLaplaceMarginal` (tangent-linear
               renewal, Gauss–Newton log-det) or
               `ExactTangentLaplaceMarginal` (tangent and adjoint renewals,
               exact log-det, TMB gradient)

All return a `FitResult` holding constrained hyperparameter draws as an
MCMCChains `Chains`, R_t draws, wall time and sampler statistics.
=#

"""
    FitResult

Output of a fit: `hyper` holds constrained hyperparameter draws, `Rt`
holds `R_t` draws (rows) on each day (columns).
"""
struct FitResult
    method::String
    hyper::Chains
    Rt::Matrix{Float64}
    seconds::Float64
    ndivergent::Int
    nleapfrog::Int
end

_constrained(θ) = collect(values(unpack_hyper(θ)))

"""
    init_hyper(rng, d)

A diffuse-but-sensible unconstrained starting point for the hyperparameters.
"""
init_hyper(rng::AbstractRNG, d::RenewalData) =
    [log(0.1), log(21.0), 0.0, log(0.3), d.logI0_mean] .+ 0.1 .* randn(rng, 5)

_thin(n, k) = unique(round.(Int, range(1, n; length = min(n, k))))

"""
    run_nuts(rng, ℓπ, θ0; n_samples, n_adapts, δ = 0.8)

AdvancedHMC NUTS (multinomial, generalised no-U-turn, Stan-style diagonal
mass-matrix and step-size adaptation) on a LogDensityProblems target with
gradients. Returns `(draws, stats)` with `draws` as `n_samples × dim`.
"""
function run_nuts(rng::AbstractRNG, ℓπ, θ0; n_samples, n_adapts, δ = 0.8)
    D = length(θ0)
    metric = DiagEuclideanMetric(D)
    ham = Hamiltonian(metric, ℓπ)
    ϵ = find_good_stepsize(rng, ham, θ0)
    integrator = Leapfrog(ϵ)
    kernel = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn()))
    adaptor = StanHMCAdaptor(MassMatrixAdaptor(metric), StepSizeAdaptor(δ, integrator))
    samples, stats = AdvancedHMC.sample(
        rng, ham, kernel, θ0, n_samples + n_adapts, adaptor, n_adapts;
        drop_warmup = true, progress = false, verbose = false
    )
    return permutedims(reduce(hcat, samples)), stats
end

function _hyper_chains(draws_per_chain)
    arr = cat((mapslices(_constrained, θs; dims = 2) for θs in draws_per_chain)...; dims = 3)
    return Chains(arr, collect(HYPER_NAMES))
end

# Run `f(chain_index)` for each chain, on threads if Julia has them.
function _over_chains(f, nchains)
    if Threads.nthreads() > 1
        return fetch.([Threads.@spawn f(c) for c in 1:nchains])
    else
        return [f(c) for c in 1:nchains]
    end
end

# R_t draws from Laplace Gaussians at thinned hyperparameter draws.
function _laplace_Rt(rng, d, latent, draws; nrt)
    t = LaplaceMarginal(d, latent; hessian = :exact)
    idx = _thin(size(draws, 1), nrt)
    return permutedims(
        reduce(
            hcat, map(idx) do i
                θ = draws[i, :]
                h = unpack_hyper(θ)
                z = laplace_draw(rng, t, θ)
                exp.(h.logR0 .+ latent_factor(latent, h.α, h.ℓ) * z)
            end
        )
    )
end

"""
    fit_joint(rng, d, latent; n_samples = 500, n_adapts = 500, nchains = 2,
              adtype = AutoMooncake(), nrt = 200)

Turing NUTS over all of `(θ, z)`. Mooncake is the default backend: with a
daily GP it is about 17× faster than ForwardDiff, which has to push every
chunk of partials through the n × n Cholesky.
"""
function fit_joint(
        rng::AbstractRNG, d::RenewalData, latent::AbstractLatent;
        n_samples = 500, n_adapts = 500, nchains = 2, adtype = AutoMooncake(), nrt = 200
    )
    model = renewal_gp(d, latent)
    seeds = rand(rng, UInt, nchains)
    inits = [
        InitFromParams(
            (; NamedTuple{HYPER_NAMES}(_constrained(init_hyper(rng, d)))...,
                z = zeros(nlatent(latent)))
        ) for _ in 1:nchains
    ]
    secs = @elapsed chns = _over_chains(nchains) do c
        sample(
            Xoshiro(seeds[c]), model, NUTS(n_adapts, 0.8; adtype), n_samples;
            chain_type = Chains, progress = false, initial_params = inits[c]
        )
    end
    chn = chainscat(chns...)
    hyper = chn[collect(HYPER_NAMES)]
    hy = Array(hyper)
    zs = Array(group(chn, :z))
    idx = _thin(size(hy, 1), nrt)
    Rt = permutedims(
        reduce(
            hcat, map(idx) do i
                α, ℓ, logR0 = hy[i, 1], hy[i, 2], hy[i, 3]
                exp.(logR0 .+ latent_factor(latent, α, ℓ) * zs[i, :])
            end
        )
    )
    return FitResult(
        "Joint NUTS", hyper, Rt, secs,
        Int(sum(chn[:numerical_error])), Int(sum(chn[:n_steps]))
    )
end

"""
    fit_laplace(rng, d, latent; target = :implicit, hessian = :exact,
                n_samples = 500, n_adapts = 500, nchains = 2, nrt = 200)

NUTS over the hyperparameters of a Laplace marginal with exact gradients:

* `target = :implicit` uses [`LaplaceMarginal`](@ref) (ImplicitDifferentiation,
  with the `:exact` or `:gauss_newton` log-det);
* `target = :tangent` uses [`TangentLaplaceMarginal`](@ref) (tangent-linear
  renewal, Gauss–Newton log-det);
* `target = :exact` uses [`ExactTangentLaplaceMarginal`](@ref) (tangent and
  adjoint renewals, exact log-det, TMB gradient).

`hessian` only applies to `:implicit`.
"""
function fit_laplace(
        rng::AbstractRNG, d::RenewalData, latent::AbstractLatent;
        target = :implicit, hessian = :exact,
        n_samples = 500, n_adapts = 500, nchains = 2, nrt = 200
    )
    target in (:implicit, :tangent, :exact) || throw(ArgumentError("unknown target $target"))
    seeds = rand(rng, UInt, nchains)
    inits = [init_hyper(rng, d) for _ in 1:nchains]
    secs = @elapsed out = _over_chains(nchains) do c
        t = target === :tangent ? TangentLaplaceMarginal(d, latent) :
            target === :exact ? ExactTangentLaplaceMarginal(d, latent) :
            LaplaceMarginal(d, latent; hessian)
        run_nuts(Xoshiro(seeds[c]), t, inits[c]; n_samples, n_adapts)
    end
    draws = first.(out)
    stats = reduce(vcat, last.(out))
    label = target === :tangent ? "Laplace-GN + tangent" :
        target === :exact ? "Laplace + TMB" :
        hessian === :exact ? "Laplace + IFT" : "Laplace-GN + IFT"
    return FitResult(
        label, _hyper_chains(draws), _laplace_Rt(rng, d, latent, reduce(vcat, draws); nrt),
        secs, count(s -> s.numerical_error, stats), sum(s -> s.n_steps, stats)
    )
end

"""
    marginal_logdensity(d, latent)

The MarginalLogDensities.jl Laplace marginal of the Turing model, built
with `DynamicPPL.marginalize`. `getlogjoint_internal` keeps the link
Jacobian, so it is a proper target in unconstrained space, and the Hessian
is dense ForwardDiff (the latent Hessian of a renewal model has no sparsity
to exploit).
"""
function marginal_logdensity(d::RenewalData, latent::AbstractLatent)
    return DynamicPPL.marginalize(
        renewal_gp(d, latent), [@varname(z)];
        getlogprob = DynamicPPL.getlogjoint_internal,
        hess_adtype = AutoForwardDiff(),
    )
end

"""
    fit_mld(rng, d, latent; n_samples = 200, n_adapts = 200, nchains = 1, nrt = 200)

NUTS over the MarginalLogDensities.jl marginal. It cannot be differentiated
by AD, so this follows its documentation and uses finite differences.
"""
function fit_mld(
        rng::AbstractRNG, d::RenewalData, latent::AbstractLatent;
        n_samples = 200, n_adapts = 200, nchains = 1, nrt = 200
    )
    seeds = rand(rng, UInt, nchains)
    inits = [init_hyper(rng, d) for _ in 1:nchains]
    secs = @elapsed out = _over_chains(nchains) do c
        ℓπ = ADgradient(AutoFiniteDiff(), marginal_logdensity(d, latent))
        run_nuts(Xoshiro(seeds[c]), ℓπ, inits[c]; n_samples, n_adapts)
    end
    draws = first.(out)
    stats = reduce(vcat, last.(out))
    return FitResult(
        "MLD + FiniteDiff", _hyper_chains(draws),
        _laplace_Rt(rng, d, latent, reduce(vcat, draws); nrt),
        secs, count(s -> s.numerical_error, stats), sum(s -> s.n_steps, stats)
    )
end
