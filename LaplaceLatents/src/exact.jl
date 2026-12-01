#=
The exact-Hessian Laplace marginal at tangent-linear cost, with its gradient
by the TMB recipe (Kristensen et al. 2016, section 4.1).

1. Exact precision without nested AD. With s = ∂ℓ/∂η, D = −∂²ℓ/∂η² (η = log μ),
   w = s ./ μ and J = ∂η/∂z,

       P = −∇²_z F = I + Jᵀ diag(D + s) J − M,    M = Σ_t w_t ∇²_z μ_t.

   The second-order tangent of the renewal, for latent directions a and b, is
   again a recurrence with gain R:

       d²I_t = R_t Σ_s g_s d²I_{t−s} + q_t,
       q_t   = b_t dI_t[a] + a_t dI_t[b] − I_t a_t b_t,

   followed by the delay. M only needs w · d²μ, which is linear in q, so
   one adjoint pass λ = (renewal ∘ delay)ᵀ w gives every entry at once:

       M_ab = Σ_t λ_t q_t[a, b]
       M    = Lᵀ Λ dI + dIᵀ Λ L − Lᵀ diag(λ ⊙ I) L,    Λ = diag(λ).

   That is one backward recurrence plus a few n × m products: no m²-wide
   second-order tangents and no AD.

2. Gradient (TMB, eqs. 7–8). With φ(z, θ) = ½ log det P(z, θ) and the mode ẑ(θ),

       d/dθ log q = ∂_θ[log p(θ) + F] − ∂_θ φ − λ_zᵀ ∂_θ ∇_z F,    λ_z = P⁻¹ ∂_z φ.

   ∂φ = ½ tr(P⁻¹ ∂P) is the gradient of ψ(z, θ) = ½ ⟨S, P(z, θ)⟩ with S = P⁻¹
   held fixed: one reverse sweep (Mooncake) through the code above, whatever
   the number of hyperparameters. The last term is forward mode in θ through
   the analytic z-gradient, with λ_z fixed. One factorisation of P (Cholesky,
   or LU where P is not positive definite) serves the value, S and λ_z, so no
   iterative refinement is needed.
=#

"""
    tangent_adjoint(d, R, w)

Adjoint of the tangent-linear map `q ↦ dμ` (renewal with gain `R`, zero
history and input `q`, then the delay): returns `λ` with `λ ⋅ q = w ⋅ dμ(q)`
for every `q`.
"""
function tangent_adjoint(d::RenewalData, R::AbstractVector, w::AbstractVector)
    n = length(R)
    T = promote_type(eltype(R), eltype(w))
    gi, ξ = d.gi, d.delay
    c = zeros(T, n)
    for τ in 1:n, k in eachindex(ξ)
        t = τ + k - 1 # ξ[k] is the delay of k - 1 days
        t <= n && (c[τ] += ξ[k] * w[t])
    end
    λ = zeros(T, n)
    for τ in n:-1:1
        acc = c[τ]
        for s in eachindex(gi)
            t = τ + s
            t <= n && (acc += gi[s] * R[t] * λ[t])
        end
        λ[τ] = acc
    end
    return λ
end

"""
    exact_precision(d, h, L, z)

Exact negative Hessian `−∇²_z F` of `F(z) = log p(y | L z, h) + log N(z; 0, I)`
from the first-order tangent and one adjoint pass (see the notes at the top
of `src/exact.jl`). Any eltype flows through, so it can be differentiated.
"""
function exact_precision(d::RenewalData, h, L, z)
    er = expected_reports(d, L * z, h.logR0, h.logI0)
    R, Iₜ, μ = er.R, er.I, er.μ
    k = size(L, 2)
    T = promote_type(eltype(Iₜ), eltype(L))
    dI = d.renewal(R; history = zeros(T, k, 1), add = permutedims(Iₜ .* L)) # k × n
    J = permutedims(d.conv(dI)) ./ μ
    ϕ = inv(h.inv_sqrt_ϕ^2)
    sD = nb_score_and_weight.(d.y, μ, ϕ)
    s, D = first.(sD), last.(sD)
    λ = tangent_adjoint(d, R, s ./ μ)
    B = L' * (λ .* permutedims(dI)) # Lᵀ Λ dI
    M = B .+ B' .- L' * ((λ .* Iₜ) .* L)
    return I + J' * ((D .+ s) .* J) .- M
end

# ψ(x) = ½ ⟨S, P(z, θ)⟩ with x = [z; θ] and S fixed: its gradient is ∂φ.
function _contracted_precision(x, S, d, latent, m)
    z = x[1:m]
    h = unpack_hyper(x[(m + 1):end])
    L = latent_factor(latent, h.α, h.ℓ)
    return dot(S, exact_precision(d, h, L, z)) / 2
end

"""
    ExactTangentLaplaceMarginal(d, latent; tol = 1e-8, maxiter = 200)

Exact-Hessian Laplace marginal over the 5 unconstrained hyperparameters:
the same value as `LaplaceMarginal(d, latent; hessian = :exact)`, with the
exact precision from the tangent and adjoint renewals and the gradient by
the TMB recipe (see the notes at the top of `src/exact.jl`). Implements
LogDensityProblems with first-order capability. It warm-starts the mode
search, so use one per chain.
"""
struct ExactTangentLaplaceMarginal{D, L, B}
    gn::TangentLaplaceMarginal{D, L} # mode search and warm start
    backend::B
    prep::Base.RefValue{Any}
end

function ExactTangentLaplaceMarginal(
        d::RenewalData, latent::AbstractLatent; tol = 1.0e-8, maxiter = 200
    )
    gn = TangentLaplaceMarginal(d, latent; tol, maxiter)
    return ExactTangentLaplaceMarginal(gn, AutoMooncake(; config = nothing), Ref{Any}(nothing))
end

# Mode, a factorisation of the exact precision, and log q at θ. Like
# `LaplaceMarginal(...; hessian = :exact)` and MarginalLogDensities, it uses
# log|det P| (via LU) where the exact P is not positive definite, which only
# happens far from the posterior. The gradient formulas need only P⁻¹ and
# solves with P, so they hold for either factorisation.
function _exact_at(t::ExactTangentLaplaceMarginal, θ)
    ẑ, _, converged = tangent_mode(t.gn, θ)
    converged || (t.gn.nfail[] += 1)
    d = t.gn.data
    h = unpack_hyper(θ)
    L = latent_factor(t.gn.latent, h.α, h.ℓ)
    F = logjoint_z(d, h, L, ẑ)
    P = exact_precision(d, h, L, ẑ)
    all(isfinite, P) || throw(DomainError(θ, "non-finite exact precision"))
    C = cholesky(Symmetric(P); check = false)
    issuccess(C) || (C = lu(P))
    value = logprior_hyper(d, θ) + F + length(ẑ) * log(2π) / 2 - first(logabsdet(C)) / 2
    return ẑ, C, value
end

"""
    logmarginal(t::ExactTangentLaplaceMarginal, θ)

Exact-Hessian Laplace log marginal (including the hyperprior and link
Jacobian).
"""
logmarginal(t::ExactTangentLaplaceMarginal, θ) = last(_exact_at(t, θ))

"""
    tmb_value_and_gradient(t::ExactTangentLaplaceMarginal, θ)

`log q(y, θ)` and its gradient by the TMB recipe.
"""
function tmb_value_and_gradient(t::ExactTangentLaplaceMarginal, θ::AbstractVector)
    d, latent = t.gn.data, t.gn.latent
    ẑ, C, value = _exact_at(t, θ)
    m = length(ẑ)
    S = inv(C)
    # ∂φ for all of (z, θ) in one reverse sweep
    x = [ẑ; θ]
    contexts = (Constant(S), Constant(d), Constant(latent), Constant(m))
    if t.prep[] === nothing
        t.prep[] = DifferentiationInterface.prepare_gradient(
            _contracted_precision, t.backend, x, contexts...
        )
    end
    ∇ψ = DifferentiationInterface.gradient(
        _contracted_precision, t.prep[], t.backend, x, contexts...
    )
    λz = C \ ∇ψ[1:m]
    # ∂_θ[log p(θ) + F] − λ_zᵀ ∂_θ ∇_z F at fixed ẑ, forward mode in θ
    explicit = ForwardDiff.gradient(θ) do θx
        h = unpack_hyper(θx)
        pc = gn_pieces(d, h, latent_factor(latent, h.α, h.ℓ), ẑ; precision = false)
        logprior_hyper(d, θx) + pc.F - dot(λz, pc.g)
    end
    return value, explicit .- ∇ψ[(m + 1):end]
end

LogDensityProblems.dimension(::ExactTangentLaplaceMarginal) = length(HYPER_NAMES)
LogDensityProblems.capabilities(::Type{<:ExactTangentLaplaceMarginal}) = LogDensityProblems.LogDensityOrder{1}()

function LogDensityProblems.logdensity(t::ExactTangentLaplaceMarginal, θ)
    try
        return logmarginal(t, θ)
    catch e
        e isa Union{DomainError, PosDefException, SingularException} || rethrow()
        return -Inf
    end
end

function LogDensityProblems.logdensity_and_gradient(t::ExactTangentLaplaceMarginal, θ)
    try
        return tmb_value_and_gradient(t, θ)
    catch e
        e isa Union{DomainError, PosDefException, SingularException} || rethrow()
        return -Inf, zero(θ)
    end
end
