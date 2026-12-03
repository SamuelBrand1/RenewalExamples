#=
An EpiNow2-style renewal model: a GP on log R_t drives a renewal process
(ComposableRecurrences.Recurrence), a delay turns infections into expected
reports (ComposableRecurrences.Convolution), and reports are negative
binomial.

    log R_t = log R₀ + f_t,          f = L_θ z,  z ~ N(0, I)
    I_t     = R_t Σ_{s≥1} g_s I_{t-s}
    μ_t     = Σ_{d≥0} ξ_d I_{t-d}
    y_t     ~ NegBin(mean μ_t, dispersion ϕ)

The infections before day 1 grow at r = log(R₀) / mean(g) from I₀ on day 0.
=#

"""
    RenewalData(y, gi, delay)

Observed counts `y`, a generation-interval pmf `gi` on lags `1:length(gi)`
and a delay pmf `delay` on lags `0:length(delay)-1`, plus the
ComposableRecurrences operators built from them.
"""
struct RenewalData{R, C}
    y::Vector{Int}
    gi::Vector{Float64}
    delay::Vector{Float64}
    renewal::R
    conv::C
    nseed::Int
    mean_gi::Float64
    logI0_mean::Float64
end

function RenewalData(y::AbstractVector{<:Integer}, gi::AbstractVector, delay::AbstractVector)
    gi = collect(Float64, gi) ./ sum(gi)
    delay = collect(Float64, delay) ./ sum(delay)
    nseed = max(length(gi), length(delay))
    mean_gi = sum(gi .* (1:length(gi)))
    logI0_mean = log(max(mean(y[1:min(7, end)]), 1.0))
    return RenewalData(
        collect(Int, y), gi, delay, Recurrence(gi), Convolution(delay),
        nseed, mean_gi, logI0_mean
    )
end

Base.length(d::RenewalData) = length(d.y)

"""
    priors(d::RenewalData)

The hyperparameter priors, in the order the Turing model draws them.
"""
priors(d::RenewalData) = (
    α = truncated(Normal(0, 0.2), 0, Inf),
    ℓ = LogNormal(log(21.0), 0.5),
    logR0 = Normal(0, 0.5),
    inv_sqrt_ϕ = truncated(Normal(0, 1), 0, Inf),
    logI0 = Normal(d.logI0_mean, 1),
)

const HYPER_NAMES = (:α, :ℓ, :logR0, :inv_sqrt_ϕ, :logI0)

"""
    seed_history(d, logR0, logI0)

Infections on the `d.nseed` days before day 1, oldest first, growing at
`r = logR0 / mean(gi)` to `exp(logI0)` on day 0.
"""
function seed_history(d::RenewalData, logR0, logI0)
    r = logR0 / d.mean_gi
    return [exp(logI0 + r * (s - d.nseed)) for s in 1:d.nseed]
end

"""
    expected_reports(d, f, logR0, logI0)

Run the renewal and the delay for latent `f` (length `length(d)`). Returns
`(; R, I, μ)`.
"""
function expected_reports(d::RenewalData, f, logR0, logI0)
    R = exp.(logR0 .+ f)
    seed = seed_history(d, logR0, logI0)
    I = d.renewal(R; history = seed)
    μ = d.conv(I; history = seed)
    return (; R, I, μ)
end

"""
    negbin(μ, ϕ)

Negative binomial with mean `μ` and dispersion `ϕ` (variance `μ + μ²/ϕ`).
Argument checks are off so that an overflowing `μ` gives a `-Inf` log
density (which optimiser line searches back off from) rather than an error.
"""
negbin(μ, ϕ) = NegativeBinomial(ϕ, ϕ / (ϕ + μ); check_args = false)

"""
    loglik(d, μ, ϕ)

Negative binomial log-likelihood of `d.y` given expected reports `μ`.
"""
function loglik(d::RenewalData, μ, ϕ)
    s = zero(promote_type(eltype(μ), typeof(ϕ)))
    for t in eachindex(d.y)
        s += logpdf(negbin(μ[t], ϕ), d.y[t])
    end
    return s
end

"""
    nb_score_and_weight(y, μ, ϕ)

Derivatives of the negative binomial log-likelihood with respect to
`η = log μ`: the score `s = ∂ℓ/∂η` and the weight `D = -∂²ℓ/∂η²`. These
give the Gauss–Newton Hessian `JᵀDJ`.
"""
function nb_score_and_weight(y, μ, ϕ)
    s = y - (y + ϕ) * μ / (ϕ + μ)
    D = (y + ϕ) * μ * ϕ / (ϕ + μ)^2
    return s, D
end

"""
    renewal_gp(d::RenewalData, latent::AbstractLatent, y = d.y)

The Turing model, conditioned on the counts `y`. Hyperparameters come first and `z` last, so the linked
parameter vector is `[θ; z]` with `θ` in [`HYPER_NAMES`](@ref) order.
"""
@model function renewal_gp(d::RenewalData, latent::AbstractLatent, y = d.y)
    p = priors(d)
    α ~ p.α
    ℓ ~ p.ℓ
    logR0 ~ p.logR0
    inv_sqrt_ϕ ~ p.inv_sqrt_ϕ
    logI0 ~ p.logI0
    z ~ MvNormal(zeros(nlatent(latent)), I)
    f = latent_factor(latent, α, ℓ) * z
    μ = expected_reports(d, f, logR0, logI0).μ
    ϕ = inv(inv_sqrt_ϕ^2)
    y ~ product_distribution(negbin.(μ, ϕ))
    return (; f, μ)
end

"""
    simulate(rng, Rt, gi, delay; I0, ϕ)

Simulate reports from a known `Rt` path with the same renewal, seeding and
delay as the model. Returns `(; y, μ, I)`.
"""
function simulate(rng::AbstractRNG, Rt, gi, delay; I0, ϕ)
    d = RenewalData(ones(Int, length(Rt)), gi, delay)
    logR0 = log(Rt[1])
    (; I, μ) = expected_reports(d, log.(Rt) .- logR0, logR0, log(I0))
    y = [rand(rng, negbin(m, ϕ)) for m in μ]
    return (; y, μ, I)
end

"""
    simulate(rng, gi, delay, latent, h; z = randn(rng, nlatent(latent)))

Simulate reports from the model itself: latent weights `z`, the GP
`f = latent_factor(latent, h.α, h.ℓ) * z` and the constrained
hyperparameters `h` (a NamedTuple with the fields of [`HYPER_NAMES`](@ref)),
so every hyperparameter has a true value. Returns `(; y, μ, I, R, z)`.
"""
function simulate(rng::AbstractRNG, gi, delay, latent::AbstractLatent, h; z = randn(rng, nlatent(latent)))
    n = ntimes(latent)
    d = RenewalData(ones(Int, n), gi, delay)
    f = latent_factor(latent, h.α, h.ℓ) * z
    (; R, I, μ) = expected_reports(d, f, h.logR0, h.logI0)
    ϕ = inv(h.inv_sqrt_ϕ^2)
    y = [rand(rng, negbin(m, ϕ)) for m in μ]
    return (; y, μ, I, R, z)
end

"""
    load_epinow2(dir)

Read `epinow2_example.csv` and `epinow2_pmfs.csv` (written by
`data/export_epinow2.R`) into a [`RenewalData`](@ref) and the dates.
"""
function load_epinow2(dir)
    cases = CSV.read(joinpath(dir, "epinow2_example.csv"), DataFrame)
    pmfs = CSV.read(joinpath(dir, "epinow2_pmfs.csv"), DataFrame)
    gi = sort(pmfs[pmfs.kind .== "gi", :], :lag).p
    delay = sort(pmfs[pmfs.kind .== "delay", :], :lag).p
    return RenewalData(cases.y, gi, delay), Date.(cases.date)
end
