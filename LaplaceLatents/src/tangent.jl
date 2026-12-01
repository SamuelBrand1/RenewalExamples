#=
A faster Gauss–Newton Laplace marginal using analytic tangent-linear
derivatives instead of generic AD.

1. Tangent-linear renewal. A perturbation df of the latent satisfies

       dI_t = R_t Σ_s g_s dI_{t-s} + I_t df_t,   dμ = ξ ∗ dI,

   which is itself a ComposableRecurrences `Recurrence` (gain R, add I .* df)
   followed by the same `Convolution`. Running one stratum per direction
   gives J = ∂log μ/∂z for every column of L_θ in one call. The score, the
   gradient ∇_z F = Jᵀs − z and the Gauss–Newton precision I + JᵀDJ then need
   no AD.

2. Implicit derivative of ẑ(θ) without a dense exact Hessian. The IFT says
   P_ex dẑ = ∂_θ∇_zF dθ, where P_ex = −∇²_z F. We solve it with the
   Gauss–Newton Cholesky (already computed by the mode solver) as the
   solve, plus iterative refinement whose residuals use exact Hessian–matrix
   products: ForwardDiff duals (one per θ direction) pushed through the
   analytic gradient. Each refinement step cuts the residual by about 1e-2
   on the examples here, so reaching the default 1e-8 relative tolerance
   takes about three Hessian–matrix products. NUTS needs nothing tighter:
   it stays exact for any position-dependent gradient field, and only its
   efficiency depends on the gradient's accuracy.

The log-det term uses the Gauss–Newton precision. Its θ-derivative,
including the dependence through ẑ(θ), comes from the same width-p duals
pushed through the tangent-linear Jacobian. p (5 hyperparameters) is much
smaller than the number of latents, so forward mode in θ is the right
direction here; a reverse-mode adjoint would pay off if p grew (e.g.
uncertain delays or day-of-week effects).
=#

"""
    eta_jacobian(d, f, logR0, logI0, V) -> (μ, J)

Expected reports `μ` at latent `f` and `J = ∂log μ/∂w` for `f + V w`, from
the tangent-linear renewal run with one ComposableRecurrences stratum per
column of `V`. Any eltype (e.g. duals) flows through.
"""
function eta_jacobian(d::RenewalData, f, logR0, logI0, V)
    (; R, I, μ) = expected_reports(d, f, logR0, logI0)
    k = size(V, 2)
    T = promote_type(eltype(I), eltype(V))
    dI = d.renewal(R; history = zeros(T, k, 1), add = permutedims(I .* V))
    dμ = d.conv(dI)
    return μ, permutedims(dμ) ./ μ
end

"""
    jtdj(J, D)

`Jᵀ Diagonal(D) J`. For dual-valued inputs, the value and each partial are
formed with BLAS products (`Ṗ = Sᵀ + S + JᵀḊJ` with `S = J̇ᵀDJ`) instead of
generic dual matrix multiplication.
"""
jtdj(J::AbstractMatrix{<:AbstractFloat}, D::AbstractVector{<:AbstractFloat}) = J' * (D .* J)

function jtdj(J::AbstractMatrix{ForwardDiff.Dual{T, V, N}}, D::AbstractVector) where {T, V <: AbstractFloat, N}
    Jv = ForwardDiff.value.(J)
    Dv = ForwardDiff.value.(D)
    DJ = Dv .* Jv
    Pv = Jv' * DJ
    Pk = ntuple(Val(N)) do k
        Jk = ForwardDiff.partials.(J, k)
        Dk = D isa AbstractVector{<:ForwardDiff.Dual} ? ForwardDiff.partials.(D, k) : zero(Dv)
        S = Jk' * DJ
        S .+ S' .+ Jv' * (Dk .* Jv)
    end
    return map(CartesianIndices(Pv)) do i
        ForwardDiff.Dual{T}(Pv[i], ForwardDiff.Partials(ntuple(k -> Pk[k][i], Val(N))))
    end
end

"""
    gn_pieces(d, h, L, z; precision = true)

Value, gradient and Gauss–Newton precision of `F(z) = log p(y | L z, h) +
log N(z; 0, I)` from the tangent-linear Jacobian: `(; F, g, P, J)`. With
`precision = false`, `P` is `nothing`.
"""
function gn_pieces(d::RenewalData, h, L, z; precision = true)
    μ, J = eta_jacobian(d, L * z, h.logR0, h.logI0, L)
    ϕ = inv(h.inv_sqrt_ϕ^2)
    sD = nb_score_and_weight.(d.y, μ, ϕ)
    s, D = first.(sD), last.(sD)
    F = loglik(d, μ, ϕ) - sum(abs2, z) / 2 - length(z) * log(2π) / 2
    g = J' * s .- z
    P = precision ? I + jtdj(J, D) : nothing
    return (; F, g, P, J)
end

"""
    grad_z(d, h, L, z)

`∇_z F` only, via the tangent-linear Jacobian.
"""
grad_z(d::RenewalData, h, L, z) = gn_pieces(d, h, L, z; precision = false).g

"""
    TangentLaplaceMarginal(d, latent; tol = 1e-8, maxiter = 200, refine = 8, rtol_ift = 1e-8)

Gauss–Newton Laplace marginal over the 5 unconstrained hyperparameters,
with the same value as `LaplaceMarginal(d, latent; hessian = :gauss_newton)`
but derivatives from the tangent-linear renewal and a Gauss–Newton
preconditioned implicit-function solve (see the notes at the top of
`src/tangent.jl`). Implements LogDensityProblems with first-order
capability. It warm-starts the mode search, so use one per chain.

`tol` is the gradient tolerance of the mode search; `refine` caps the
refinement steps of the implicit-function solve and `rtol_ift` sets its
relative residual tolerance.
"""
struct TangentLaplaceMarginal{D, L}
    data::D
    latent::L
    zcache::Vector{Float64}
    tol::Float64
    maxiter::Int
    refine::Int
    rtol_ift::Float64
    nfail::Base.RefValue{Int}
end

function TangentLaplaceMarginal(
        d::RenewalData, latent::AbstractLatent;
        tol = 1.0e-8, maxiter = 200, refine = 8, rtol_ift = 1.0e-8
    )
    return TangentLaplaceMarginal(
        d, latent, zeros(nlatent(latent)), tol, maxiter, refine, rtol_ift, Ref(0)
    )
end

"""
    tangent_mode(t, θ::AbstractVector{<:AbstractFloat})

Damped Gauss–Newton search for `ẑ(θ)`. Returns `(ẑ, cholesky(P_GN), converged)`.

It warm-starts from the last converged mode, or from `z = 0` if that has the
higher log joint. A big move in `(α, ℓ)` changes `L_θ`, so the old `z` can
land far from the new mode. If the search does not converge, it is retried
once from `z = 0`.
"""
function tangent_mode(t::TangentLaplaceMarginal, θ::AbstractVector{<:AbstractFloat})
    d = t.data
    h = unpack_hyper(θ)
    L = latent_factor(t.latent, h.α, h.ℓ)
    obj(w) = -logjoint_z(d, h, L, w)
    z0 = zeros(length(t.zcache))
    f0 = obj(z0)
    fw = obj(t.zcache)
    warm = isfinite(fw) && !(fw > f0)
    z, pc, converged = _gn_search(obj, d, h, L, warm ? copy(t.zcache) : z0, t.tol, t.maxiter)
    if !converged && warm
        z, pc, converged = _gn_search(obj, d, h, L, z0, t.tol, t.maxiter)
    end
    converged && (t.zcache .= z)
    return z, cholesky(Symmetric(pc.P)), converged
end

function _gn_search(obj, d, h, L, z, tol, maxiter)
    fz = obj(z)
    pc = gn_pieces(d, h, L, z)
    for _ in 1:maxiter
        maximum(abs, pc.g) < tol && return z, pc, true
        δ = cholesky(Symmetric(pc.P)) \ pc.g
        step = 1.0
        znew, fnew = z, fz
        while step > 1.0e-10
            znew = z .+ step .* δ
            fnew = obj(znew)
            isfinite(fnew) && fnew <= fz - 1.0e-4 * step * dot(pc.g, δ) + _ftol(fz) && break
            step /= 2
        end
        step <= 1.0e-10 && break
        z, fz = znew, fnew
        pc = gn_pieces(d, h, L, z)
    end
    return z, pc, false
end

struct _HessTag end

"""
    tangent_mode(t, θ::AbstractVector{<:ForwardDiff.Dual})

`ẑ(θ)` as duals carrying `dẑ/dθ`. The implicit-function solve uses the
Gauss–Newton factor with iterative refinement against exact Hessian–matrix
products.
"""
function tangent_mode(
        t::TangentLaplaceMarginal, θ::AbstractVector{ForwardDiff.Dual{T, V, N}}
    ) where {T, V <: AbstractFloat, N}
    d = t.data
    θv = ForwardDiff.value.(θ)
    ẑ, C, converged = tangent_mode(t, θv)
    hv = unpack_hyper(θv)
    Lv = latent_factor(t.latent, hv.α, hv.ℓ)
    # rhs: ∂_θ∇_zF · θ̇ for each of the N input directions
    hd = unpack_hyper(θ)
    gθ = grad_z(d, hd, latent_factor(t.latent, hd.α, hd.ℓ), ẑ)
    rhs = [ForwardDiff.partials(gθ[i], k) for i in eachindex(gθ), k in 1:N]
    # solve P_ex X = rhs; P_ex X = −(∂_z∇_zF) X via duals along the columns of X
    X = C \ rhs
    for _ in 1:t.refine
        zd = [
            ForwardDiff.Dual{_HessTag}(ẑ[i], ForwardDiff.Partials(ntuple(k -> X[i, k], Val(N))))
                for i in eachindex(ẑ)
        ]
        gz = grad_z(d, hv, Lv, zd)
        R = rhs .+ [ForwardDiff.partials(gz[i], k) for i in eachindex(gz), k in 1:N]
        maximum(abs, R) <= t.rtol_ift * max(1.0, maximum(abs, rhs)) && break
        X .+= C \ R
    end
    zdual = [ForwardDiff.Dual{T}(ẑ[i], ForwardDiff.Partials(ntuple(k -> V(X[i, k]), Val(N)))) for i in eachindex(ẑ)]
    return zdual, C, converged
end

"""
    logmarginal(t::TangentLaplaceMarginal, θ)

Gauss–Newton Laplace log marginal (including the hyperprior and link
Jacobian).
"""
function logmarginal(t::TangentLaplaceMarginal, θ)
    ẑ, _, converged = tangent_mode(t, θ)
    converged || (t.nfail[] += 1)
    d = t.data
    h = unpack_hyper(θ)
    L = latent_factor(t.latent, h.α, h.ℓ)
    pc = gn_pieces(d, h, L, ẑ)
    ld, _ = logdet_pd(pc.P)
    return logprior_hyper(d, θ) + pc.F + length(ẑ) * log(2π) / 2 - ld / 2
end

LogDensityProblems.dimension(::TangentLaplaceMarginal) = length(HYPER_NAMES)
LogDensityProblems.capabilities(::Type{<:TangentLaplaceMarginal}) = LogDensityProblems.LogDensityOrder{1}()

function LogDensityProblems.logdensity(t::TangentLaplaceMarginal, θ)
    try
        return logmarginal(t, θ)
    catch e
        e isa Union{DomainError, PosDefException, SingularException} || rethrow()
        return -Inf
    end
end

function LogDensityProblems.logdensity_and_gradient(t::TangentLaplaceMarginal, θ)
    try
        return DifferentiationInterface.value_and_gradient(
            x -> logmarginal(t, x), AutoForwardDiff(), θ
        )
    catch e
        e isa Union{DomainError, PosDefException, SingularException} || rethrow()
        return -Inf, zero(θ)
    end
end
