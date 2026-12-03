"""
    LaplaceLatents

Laplace-marginalised Gaussian-process renewal models: the latent GP on
log R_t is integrated out with a Laplace approximation (Rasmussen & Williams
ch. 3, generalised to a non-factorising renewal likelihood), and NUTS runs
over the hyperparameters only. The renewal and delay steps are
ComposableRecurrences.jl operators, the conditional mode is differentiated
with ImplicitDifferentiation.jl, and the result is compared with a joint fit
and with MarginalLogDensities.jl.
"""
module LaplaceLatents

using AdvancedHMC: AdvancedHMC, DiagEuclideanMetric, Hamiltonian, find_good_stepsize,
    Leapfrog, HMCKernel, Trajectory, MultinomialTS, GeneralisedNoUTurn, StanHMCAdaptor,
    MassMatrixAdaptor, StepSizeAdaptor
using ComposableRecurrences: Recurrence, Convolution
using CSV: CSV
using DataFrames: DataFrame
using Dates: Date
using DifferentiationInterface: DifferentiationInterface, Constant
using ADTypes: AutoForwardDiff, AutoFiniteDiff, AutoMooncake
using Distributions
using DynamicPPL: DynamicPPL, @varname, InitFromParams
using ForwardDiff: ForwardDiff
using ImplicitDifferentiation: ImplicitDifferentiation, ImplicitFunction, MatrixRepresentation
using LinearAlgebra
using LogDensityProblems: LogDensityProblems
using LogDensityProblemsAD: ADgradient
using LogExpFunctions: logsumexp
using MarginalLogDensities: MarginalLogDensities
using MCMCChains: MCMCChains, Chains, chainscat, group
using Mooncake: Mooncake
using PSIS: psis
using Random: AbstractRNG, Xoshiro
using Statistics: mean, quantile
using Turing: Turing, @model, NUTS

export ExactGP, HSGP, nlatent, latent_factor, chol_lower
export RenewalData, renewal_gp, expected_reports, simulate, load_epinow2, priors, HYPER_NAMES
export LaplaceMarginal, logmarginal, unpack_hyper, pack_hyper, laplace_gaussian,
    laplace_draw, logjoint_z, logprior_hyper, neg_hessian
export TangentLaplaceMarginal, eta_jacobian, gn_pieces
export ExactTangentLaplaceMarginal, exact_precision, tangent_adjoint, tmb_value_and_gradient
export FitResult, fit_joint, fit_laplace, fit_mld, marginal_logdensity, run_nuts, init_hyper
export pareto_khat, hessian_check, cost_table, Rt_summary

include("latents.jl")
include("model.jl")
include("laplace.jl")
include("tangent.jl")
include("exact.jl")
include("fits.jl")
include("diagnostics.jl")

end
