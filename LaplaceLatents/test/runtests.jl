
using LaplaceLatents
using LaplaceLatents: logdet_pd, matern32
using DynamicPPL, ForwardDiff, FiniteDiff, LinearAlgebra, LogDensityProblems, Random, Test

const DATA = joinpath(@__DIR__, "..", "data")

d0, _ = load_epinow2(DATA)
rng = Xoshiro(2024)
n = 40
Rt = [1.0 + 0.3 * tanh((20 - t) / 6) for t in 1:n]
sim = simulate(rng, Rt, d0.gi, d0.delay; I0 = 100.0, ϕ = 20.0)
d = RenewalData(sim.y, d0.gi, d0.delay)
θ = [log(0.15), log(20.0), log(1.2), log(0.2), log(100.0)]

@testset "LaplaceLatents" begin
    @testset "renewal and delay match a hand-written loop" begin
        f = 0.1 .* randn(rng, n)
        logR0, logI0 = 0.1, log(50.0)
        (; R, I, μ) = expected_reports(d, f, logR0, logI0)
        seed = LaplaceLatents.seed_history(d, logR0, logI0)
        full = copy(seed)
        for t in 1:n
            push!(full, R[t] * sum(d.gi[s] * full[end - s + 1] for s in eachindex(d.gi)))
        end
        @test I ≈ full[(end - n + 1):end]
        μloop = [
            sum(d.delay[k + 1] * full[length(seed) + t - k] for k in 0:(length(d.delay) - 1))
                for t in 1:n
        ]
        @test μ ≈ μloop
    end

    @testset "Cholesky forward rule" begin
        K(p) = matern32.(abs.((1:30) .- (1:30)'), p[1]) .* p[2]^2 + 1.0e-6 * I
        logdetK(p) = 2sum(log, diag(chol_lower(K(p))))
        logdetK_generic(p) = logdet(cholesky(Symmetric(K(p))))
        p = [7.0, 0.5]
        @test ForwardDiff.gradient(logdetK, p) ≈ ForwardDiff.gradient(logdetK_generic, p)
        @test ForwardDiff.hessian(logdetK, p) ≈ ForwardDiff.hessian(logdetK_generic, p)
        @test first(logdet_pd([1.0 2.0; 2.0 1.0])) ≈ log(3)
        @test !last(logdet_pd([1.0 2.0; 2.0 1.0]))
    end

    @testset "HSGP approximates the exact GP covariance" begin
        α, ℓ = 0.2, 10.0
        Lh = latent_factor(HSGP(n; M = 40), α, ℓ)
        Le = latent_factor(ExactGP(n), α, ℓ)
        mid = 10:30
        @test maximum(abs, (Lh * Lh')[mid, mid] - (Le * Le')[mid, mid]) < 0.05 * α^2
    end

    for latent in (HSGP(n; M = 15), ExactGP(n))
        @testset "$(nameof(typeof(latent)))" begin
            model = renewal_gp(d, latent)
            z = 0.3 .* randn(rng, nlatent(latent))
            h = unpack_hyper(θ)
            L = latent_factor(latent, h.α, h.ℓ)

            @testset "log joint matches DynamicPPL" begin
                ldf = DynamicPPL.LogDensityFunction(
                    model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
                )
                @test logprior_hyper(d, θ) + logjoint_z(d, h, L, z) ≈
                    LogDensityProblems.logdensity(ldf, vcat(θ, z))
            end

            t = LaplaceMarginal(d, latent; hessian = :exact)
            lq = logmarginal(t, θ)

            @testset "Laplace marginal matches MarginalLogDensities" begin
                mld = marginal_logdensity(d, latent)
                @test lq ≈ mld(θ) atol = 1.0e-6
                @test t.nfail[] == 0
            end

            @testset "mode satisfies the conditions" begin
                ẑ, info = LaplaceLatents.laplace_mode(t, θ)
                @test info.converged
                @test maximum(abs, ForwardDiff.gradient(w -> logjoint_z(d, h, L, w), ẑ)) < 1.0e-6
            end

            @testset "IFT gradient matches finite differences" begin
                for hess in (:exact, :gauss_newton)
                    tt = LaplaceMarginal(d, latent; hessian = hess)
                    g = ForwardDiff.gradient(x -> logmarginal(tt, x), θ)
                    gfd = FiniteDiff.finite_difference_gradient(
                        x -> logmarginal(tt, x), θ, Val(:central)
                    )
                    @test g ≈ gfd rtol = 1.0e-4
                    v, g2 = LogDensityProblems.logdensity_and_gradient(tt, θ)
                    @test v ≈ logmarginal(tt, θ)
                    @test g2 ≈ g
                end
            end

            @testset "tangent-linear Jacobian and marginal" begin
                V = randn(rng, n, 4)
                f = L * z
                μ, J = LaplaceLatents.eta_jacobian(d, f, h.logR0, h.logI0, V)
                Jad = ForwardDiff.jacobian(
                    w -> log.(expected_reports(d, f .+ V * w, h.logR0, h.logI0).μ), zeros(4)
                )
                @test J ≈ Jad
                tl = TangentLaplaceMarginal(d, latent)
                tg = LaplaceMarginal(d, latent; hessian = :gauss_newton)
                @test logmarginal(tl, θ) ≈ logmarginal(tg, θ)
                v, g = LogDensityProblems.logdensity_and_gradient(tl, θ)
                @test v ≈ logmarginal(tg, θ)
                @test g ≈ ForwardDiff.gradient(x -> logmarginal(tg, x), θ) rtol = 1.0e-6
                @test tl.nfail[] == 0
            end

            @testset "exact precision and TMB gradient" begin
                # the adjoint renewal is the transpose of the tangent map
                R = expected_reports(d, L * z, h.logR0, h.logI0).R
                q, w = randn(rng, n), randn(rng, n)
                dμ = vec(d.conv(d.renewal(R; history = zeros(1, 1), add = permutedims(q))))
                @test dot(w, dμ) ≈ dot(tangent_adjoint(d, R, w), q)
                @test exact_precision(d, h, L, z) ≈ neg_hessian(d, h, L, z, :exact)
                te = ExactTangentLaplaceMarginal(d, latent)
                v, g = LogDensityProblems.logdensity_and_gradient(te, θ)
                @test v ≈ lq
                @test v ≈ logmarginal(te, θ)
                @test g ≈ ForwardDiff.gradient(x -> logmarginal(t, x), θ) rtol = 1.0e-6
                @test te.gn.nfail[] == 0
            end

            @testset "diagnostics run" begin
                hc = hessian_check(t, θ)
                @test hc.λmin_gn >= 1 - 1.0e-8
                @test abs(hc.Δlogq) < 1
                pk = pareto_khat(rng, t, θ; ndraws = 500)
                @test pk.khat < 0.7
                @test length(laplace_draw(rng, t, θ)) == nlatent(latent)
            end
        end
    end
end
