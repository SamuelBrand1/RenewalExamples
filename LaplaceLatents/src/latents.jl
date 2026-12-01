#=
Latent processes for log R_t, written as linear maps of standard normal
weights: f = L_θ z with z ~ N(0, I). Both variants are non-centred, and the
Laplace approximation is invariant to the map, so the centred and
non-centred forms give the same marginal.
=#

"""
    AbstractLatent

A latent Gaussian process `f = latent_factor(latent, α, ℓ) * z`, `z ~ N(0, I)`.
"""
abstract type AbstractLatent end

"""
    nlatent(latent)

Number of standard normal weights `z`.
"""
function nlatent end

"""
    matern32(d, ℓ)

Matérn-3/2 correlation at distance `d` with length scale `ℓ`.
"""
function matern32(d, ℓ)
    s = sqrt(3) * d / ℓ
    return (1 + s) * exp(-s)
end

"""
    spd_matern32(ω, ℓ)

Spectral density of the unit-variance 1-d Matérn-3/2 kernel at frequency `ω`.
"""
spd_matern32(ω, ℓ) = 4 * (sqrt(3) / ℓ)^3 / ((sqrt(3) / ℓ)^2 + ω^2)^2

"""
    ExactGP(n; jitter = 1e-6)

A Matérn-3/2 Gaussian process on the daily grid `1:n`, with
`L_θ = α * cholesky(C_ℓ + jitter * I).L`. One weight per day.
"""
struct ExactGP <: AbstractLatent
    n::Int
    jitter::Float64
    lags::Matrix{Float64}
end
ExactGP(n::Int; jitter = 1.0e-6) = ExactGP(n, jitter, abs.((1:n) .- (1:n)') .* 1.0)

nlatent(l::ExactGP) = l.n
ntimes(l::ExactGP) = l.n

function latent_factor(l::ExactGP, α, ℓ)
    C = matern32.(l.lags, ℓ) + l.jitter * I
    return α .* chol_lower(C)
end

"""
    HSGP(n; M = 25, c = 1.5)

Hilbert-space approximate Matérn-3/2 GP on `1:n` (Riutort-Mayol et al.;
EpiNow2's default), with `M` basis functions on a domain `c` times the
half-range of the data. `L_θ = Φ * Diagonal(α * sqrt(S_ℓ(√λ)))`.
"""
struct HSGP <: AbstractLatent
    Φ::Matrix{Float64}
    sqrtλ::Vector{Float64}
end

function HSGP(n::Int; M::Int = 25, c::Real = 1.5)
    x = collect(1:n) .- (n + 1) / 2
    Lb = c * maximum(abs, x)
    sqrtλ = [π * j / (2Lb) for j in 1:M]
    Φ = [sin(sqrtλ[j] * (x[i] + Lb)) / sqrt(Lb) for i in 1:n, j in 1:M]
    return HSGP(Φ, sqrtλ)
end

nlatent(l::HSGP) = length(l.sqrtλ)
ntimes(l::HSGP) = size(l.Φ, 1)

latent_factor(l::HSGP, α, ℓ) = l.Φ .* (α .* sqrt.(spd_matern32.(l.sqrtλ, ℓ)))'

#=
Cholesky with a forward-mode rule. ForwardDiff's generic Cholesky runs the
O(n³) factorisation in dual arithmetic for every chunk, even when most
partials are zero (e.g. the z-directions of a joint gradient). Here the
value is factorised once (recursively, so nested duals work) and each
non-zero partial uses the identity

    dL = L Φ(L⁻¹ dK L⁻ᵀ),  Φ = lower triangle with the diagonal halved.
=#

_allzero(x::Real) = iszero(x)
_allzero(d::ForwardDiff.Dual) = _allzero(ForwardDiff.value(d)) &&
    all(_allzero, ForwardDiff.partials(d))

"""
    chol_lower(K)

Lower Cholesky factor of the symmetric positive definite matrix `K`, as a
dense `Matrix`. Throws `PosDefException` if `K` is not positive definite.
"""
chol_lower(K::AbstractMatrix{<:AbstractFloat}) = Matrix(cholesky(Symmetric(Matrix(K), :L)).L)

function chol_lower(K::AbstractMatrix{ForwardDiff.Dual{T, V, N}}) where {T, V, N}
    L = chol_lower(ForwardDiff.value.(K))
    Linv = inv(LowerTriangular(L))
    dL = ntuple(Val(N)) do k
        dK = ForwardDiff.partials.(K, k)
        if all(_allzero, dK)
            zero(L)
        else
            M = Linv * dK * Linv'
            Φ = tril(M)
            for i in axes(Φ, 1)
                Φ[i, i] /= 2
            end
            L * Φ
        end
    end
    return map(CartesianIndices(L)) do i
        ForwardDiff.Dual{T}(L[i], ForwardDiff.Partials(ntuple(k -> dL[k][i], Val(N))))
    end
end

"""
    logdet_pd(A)

`logdet` of a symmetric positive definite matrix via [`chol_lower`](@ref);
falls back to `logabsdet` (as MarginalLogDensities does) if `A` is not
positive definite. Returns `(value, isposdef)`.
"""
function logdet_pd(A)
    try
        Lc = chol_lower(A)
        return 2 * sum(log, diag(Lc)), true
    catch e
        e isa PosDefException || rethrow()
        return first(logabsdet(A)), false
    end
end
