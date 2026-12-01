#=
Laplace-marginalised log density over the hyperparameters θ, with exact
gradients via the implicit function theorem.

For unconstrained θ (see `unpack_hyper`) and latent weights z,

    log p(y, z, θ) = log p(θ) + log p(y | L_θ z, θ) + log N(z; 0, I)

The conditional mode ẑ(θ) solves ∇_z log p(y, z, θ) = 0. The Laplace
approximation to the marginal is

    log q(y, θ) = log p(y, ẑ, θ) + (m/2) log 2π − ½ log det(−∇²_z log p(y, ẑ, θ))

`ẑ(θ)` is an `ImplicitDifferentiation.ImplicitFunction`: the solver is a
damped Gauss–Newton/Newton iteration and the conditions are the z-gradient.
Under ForwardDiff, ImplicitDifferentiation returns ẑ as duals carrying
dẑ/dθ = −(∂²/∂z²)⁻¹ ∂²/∂z∂θ, and the rest of log q(y, θ) is ordinary code
(with nested ForwardDiff for the Hessian). The total derivative therefore
includes the log-det term's dependence on ẑ(θ), which is the part an
envelope-theorem shortcut misses.

The Hessian in the log-det term is either `:exact` (what
MarginalLogDensities.jl uses) or `:gauss_newton`, I + JᵀDJ with J = ∂log μ/∂z,
which needs only a Jacobian and is always positive definite. NUTS stays
exact for whichever log q is chosen.
=#

"""
    unpack_hyper(θ)

Map the unconstrained hyperparameter vector to the model's parameters. The
transforms match Turing's default links (log for the positive ones).
"""
unpack_hyper(θ) = (
    α = exp(θ[1]), ℓ = exp(θ[2]), logR0 = θ[3], inv_sqrt_ϕ = exp(θ[4]), logI0 = θ[5],
)

"""
    pack_hyper(h)

Inverse of [`unpack_hyper`](@ref).
"""
pack_hyper(h) = [log(h.α), log(h.ℓ), h.logR0, log(h.inv_sqrt_ϕ), h.logI0]

"""
    logprior_hyper(d, θ)

Log prior of unconstrained `θ`, including the log-Jacobian of the links.
"""
function logprior_hyper(d::RenewalData, θ)
    h = unpack_hyper(θ)
    p = priors(d)
    return logpdf(p.α, h.α) + logpdf(p.ℓ, h.ℓ) + logpdf(p.logR0, h.logR0) +
        logpdf(p.inv_sqrt_ϕ, h.inv_sqrt_ϕ) + logpdf(p.logI0, h.logI0) +
        θ[1] + θ[2] + θ[4]
end

"""
    logjoint_z(d, h, L, z)

`log p(y | L z, h) + log N(z; 0, I)` for constrained hyperparameters `h` and
latent factor `L`.
"""
function logjoint_z(d::RenewalData, h, L, z)
    μ = expected_reports(d, L * z, h.logR0, h.logI0).μ
    return loglik(d, μ, inv(h.inv_sqrt_ϕ^2)) - sum(abs2, z) / 2 -
        length(z) * log(2π) / 2
end

"""
    neg_hessian(d, h, L, z, mode)

`−∇²_z log p(y, z | θ)` at `z`: `mode = :exact` differentiates twice;
`mode = :gauss_newton` drops the second-derivative-of-log-μ term, giving
`I + JᵀDJ`.
"""
function neg_hessian(d::RenewalData, h, L, z, mode::Symbol)
    if mode === :exact
        H = ForwardDiff.hessian(w -> logjoint_z(d, h, L, w), z)
        return -(H + H') / 2
    elseif mode === :gauss_newton
        logμ(w) = log.(expected_reports(d, L * w, h.logR0, h.logI0).μ)
        J = ForwardDiff.jacobian(logμ, z)
        μ = exp.(logμ(z))
        ϕ = inv(h.inv_sqrt_ϕ^2)
        D = [last(nb_score_and_weight(d.y[t], μ[t], ϕ)) for t in eachindex(μ)]
        return I + J' * (D .* J)
    else
        throw(ArgumentError("unknown Hessian mode $mode"))
    end
end

# Rounding allowance in the Armijo test: near the mode the decrease in the
# objective falls below Float64 resolution relative to its size, and a strict
# test would stop the search just short of the gradient tolerance.
_ftol(f) = 64 * eps(abs(f))

"""
    ModeSolver

The `solver` of the `ImplicitFunction`: maximises `log p(y, z | θ)` in `z`
for plain-valued `θ`, warm-starting from the last mode. Returns
`(ẑ, info)`.
"""
struct ModeSolver{D, L}
    data::D
    latent::L
    zcache::Vector{Float64}
    tol::Float64
    maxiter::Int
end

function (s::ModeSolver)(θ::AbstractVector)
    d = s.data
    h = unpack_hyper(θ)
    L = latent_factor(s.latent, h.α, h.ℓ)
    obj(w) = -logjoint_z(d, h, L, w)
    z = copy(s.zcache)
    fz = obj(z)
    if !isfinite(fz)
        fill!(z, 0)
        fz = obj(z)
    end
    converged = false
    iterations = 0
    for it in 1:s.maxiter
        iterations = it
        g = ForwardDiff.gradient(obj, z)
        if maximum(abs, g) < s.tol
            converged = true
            break
        end
        # Gauss–Newton (Fisher scoring) step: always a descent direction.
        δ = -(Symmetric(neg_hessian(d, h, L, z, :gauss_newton)) \ g)
        step = 1.0
        znew, fnew = z, fz
        while step > 1.0e-10
            znew = z .+ step .* δ
            fnew = obj(znew)
            isfinite(fnew) && fnew <= fz + 1.0e-4 * step * dot(g, δ) + _ftol(fz) && break
            step /= 2
        end
        step <= 1.0e-10 && break
        z, fz = znew, fnew
    end
    converged && (s.zcache .= z)
    return z, (; converged, iterations)
end

"""
    ModeConditions

The `conditions` of the `ImplicitFunction`: `∇_z log p(y, z | θ)`, zero at
the mode.
"""
struct ModeConditions{D, L}
    data::D
    latent::L
end

function (c::ModeConditions)(θ, z, _info)
    h = unpack_hyper(θ)
    L = latent_factor(c.latent, h.α, h.ℓ)
    return ForwardDiff.gradient(w -> logjoint_z(c.data, h, L, w), z)
end

"""
    LaplaceMarginal(d, latent; hessian = :exact, tol = 1e-8, maxiter = 200)

Laplace-approximate marginal log density over the 5 unconstrained
hyperparameters, implementing the LogDensityProblems interface with
first-order capability (exact gradients via ImplicitDifferentiation).

Stateful: it warm-starts the mode search, so use one per chain.
"""
struct LaplaceMarginal{D, L, F}
    data::D
    latent::L
    hessian::Symbol
    mode::F
    solver::ModeSolver{D, L}
    nfail::Base.RefValue{Int}
end

function LaplaceMarginal(
        d::RenewalData, latent::AbstractLatent;
        hessian::Symbol = :exact, tol = 1.0e-8, maxiter = 200
    )
    solver = ModeSolver(d, latent, zeros(nlatent(latent)), tol, maxiter)
    mode = ImplicitFunction(
        solver, ModeConditions(d, latent);
        representation = MatrixRepresentation(),
        linear_solver = ImplicitDifferentiation.DirectLinearSolver(),
        backends = (x = AutoForwardDiff(), y = AutoForwardDiff()),
    )
    return LaplaceMarginal(d, latent, hessian, mode, solver, Ref(0))
end

"""
    laplace_mode(t, θ)

`(ẑ, info)` at `θ`; `ẑ` carries IFT partials if `θ` holds duals.
"""
laplace_mode(t::LaplaceMarginal, θ) = t.mode(θ)

"""
    logmarginal(t, θ)

The Laplace log marginal `log q(y, θ)` (including the hyperprior and link
Jacobian, i.e. the log density NUTS targets).
"""
function logmarginal(t::LaplaceMarginal, θ)
    ẑ, info = laplace_mode(t, θ)
    info.converged || (t.nfail[] += 1)
    d = t.data
    h = unpack_hyper(θ)
    L = latent_factor(t.latent, h.α, h.ℓ)
    lj = logprior_hyper(d, θ) + logjoint_z(d, h, L, ẑ)
    ld, _ = logdet_pd(neg_hessian(d, h, L, ẑ, t.hessian))
    return lj + length(ẑ) * log(2π) / 2 - ld / 2
end

LogDensityProblems.dimension(::LaplaceMarginal) = length(HYPER_NAMES)
LogDensityProblems.capabilities(::Type{<:LaplaceMarginal}) = LogDensityProblems.LogDensityOrder{1}()

function LogDensityProblems.logdensity(t::LaplaceMarginal, θ)
    try
        return logmarginal(t, θ)
    catch e
        e isa Union{DomainError, PosDefException, SingularException, ArgumentError} || rethrow()
        return -Inf
    end
end

function LogDensityProblems.logdensity_and_gradient(t::LaplaceMarginal, θ)
    try
        v, g = DifferentiationInterface.value_and_gradient(
            x -> logmarginal(t, x), AutoForwardDiff(), θ
        )
        return v, g
    catch e
        e isa Union{DomainError, PosDefException, SingularException, ArgumentError} || rethrow()
        return -Inf, zero(θ)
    end
end

"""
    laplace_gaussian(t, θ; hessian = t.hessian)

The Laplace Gaussian for `z | y, θ`: returns `(ẑ, P)` with `P` the
precision (negative Hessian) at the mode.
"""
function laplace_gaussian(t::LaplaceMarginal, θ::AbstractVector{<:AbstractFloat}; hessian = t.hessian)
    ẑ, _ = laplace_mode(t, θ)
    h = unpack_hyper(θ)
    L = latent_factor(t.latent, h.α, h.ℓ)
    P = neg_hessian(t.data, h, L, ẑ, hessian)
    return ẑ, Symmetric(Matrix(P))
end

"""
    laplace_draw(rng, t, θ)

One draw of `z ~ N(ẑ(θ), P⁻¹)`, falling back to the Gauss–Newton precision
if the exact one is not positive definite.
"""
function laplace_draw(rng::AbstractRNG, t::LaplaceMarginal, θ)
    ẑ, P = laplace_gaussian(t, θ)
    C = isposdef(P) ? cholesky(P) : cholesky(laplace_gaussian(t, θ; hessian = :gauss_newton)[2])
    return ẑ .+ (C.U \ randn(rng, length(ẑ)))
end
