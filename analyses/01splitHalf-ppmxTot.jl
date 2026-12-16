using Pkg
# v2.0: absolute shared env (relative ../../simulations/ resolved to ~/papers/simulations, an empty project).
Pkg.activate(expanduser("~/software/ProductPartitionModels.jl/simulations"))
using Random
using DelimitedFiles
using LinearAlgebra
using JLD2
using KernelDensity
using FreqTables
using DataFrames
using TexTables
# using CategoricalArrays
using StatsBase
using Statistics
using StatsPlots
using Plots
# using UnicodePlots
using StatsModels
using Clustering
using CSV
using GLM
using TidierData
# v2.0: `using MCMCChains` removed (dead import; package not in shared env, nothing uses it).
using Revise
using ProductPartitionModels

include("../code/utilities.jl")
include("../code/loadNClean.jl")
include("../code/analysis.jl")

# load and clean the data
fullDf, standardization_params = loadNclean()
transform!(fullDf, [:ADHD1, :ADHD2, :ADHD3, :ADHD4] => ByRow((a1, a2, a3, a4) -> begin
  if a4 == 1
    4
  elseif a3 == 1
    3
  elseif a2 == 1
    2
  elseif a1 == 1
    1
  else
    0
  end
end) => :adhdLevel)
#CSV.write("output_v3-dl-centered/sampledDF.csv", fullDf)
fullDf  = CSV.read("output_v3-dl-centered/sampledDF.csv", DataFrame)

# combine(groupby(fullDf, :adhdLevel), [:nTotal, :nPicVocab] .=> (x -> mean(skipmissing(x))))

# fullDf = fullDf[fullDf.adhdLevel .∈ Ref([2,3,4]), :]
# fullDf.lTot= log.(0.001 .+ skipmissing(fullDf.nTotal .- minimum(skipmissing(fullDf.nTotal))))

#fullMod = lm(@formula(nPicVocab ~ age + female + uPosUrg + uLplanning + uLpers + bbRR + bbFS + bbSum + uNegUrg + ADHDcomposite), fullDf)
#selMod = lm(@formula(nTotal ~ age + female + uPosUrg + uLplanning + uLpers + bbRR + bbSum + ADHDcomposite), fullDf)
#

# partition data
A1train = innerjoin(fullDf, CSV.read("../data/a1TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1test = innerjoin(fullDf, CSV.read("../data/a1TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2train = innerjoin(fullDf, CSV.read("../data/a2TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2test = innerjoin(fullDf, CSV.read("../data/a2TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1train = A1train[completecases(A1train), :]
A2train = A2train[completecases(A2train), :]

modelVars= [:age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum]

# Split-half fits on the same ARMS train subsets used by 02-posteriorSub/03subTotStableInference:
#   model 1 trained on A1train (ARMS1 train), evaluated downstream on ARMS2
#   model 2 trained on A2train (ARMS2 train), evaluated downstream on ARMS1
# Unscaled standardized inputs (loadNclean/sampledDF), matching the most recent full-data fit.
function fit_arm(trainDF, arm_label, combined_file, stable_file, mcmc1_file, mcmc2_file)
    Xtrain = convert(Matrix{Float64}, Matrix(trainDF[:, modelVars]))
    Xtrain = hcat(ones(size(Xtrain)[1], 1), Xtrain)
    kclust = argmin([kmeans(Xtrain', i).totalcost for i in 2:20])
    kmodel = kmeans(Xtrain', kclust)
    y = convert(Vector{Float64}, trainDF[:, :nTotal])
    model = Model_PPMx(y, Xtrain, kmodel.assignments, similarity_type=:NN, sampling_model=:Reg, init_lik_rand=true)
    prec = 0.01; alph=1.0; bet=1.0
    dims = size(Xtrain)[2]
    model.prior.base = Prior_base(repeat([0.0], dims), repeat([prec], dims), repeat([alph], dims), repeat([bet], dims))
    model.prior.massParams = [1, 1]
    model.state.baseline.tau0 = 1e6
    @info "Split-half fit $arm_label: n=$(size(trainDF,1)) kmeans_k=$kclust"
    mcmc!(model, 10000; mixDPM=true)
    sim1 = mcmc!(model, 6000; mixDPM=true)
    @save mcmc1_file sim1 model
    sim2 = mcmc!(model, 6000; mixDPM=true)
    @save mcmc2_file sim2 model
    simStable = mcmc!(model, 6000; mixDPM=true)
    sim = vcat(sim1, sim2)
    model1 = model; model2 = model
    @save combined_file sim model1 model2
    simStable1 = simStable; modelStable11 = model; modelStable12 = model
    @save stable_file simStable1 modelStable11 modelStable12
    @info "Saved split-half $arm_label chains: $combined_file, $stable_file"
end

mkpath("output_v3-dl-centered")
# ARGS[1]: "1" = ARMS1 only, "2" = ARMS2 only, omitted/"all" = both (sequential).
# Prefer the separate ARMS1/ARMS2 SLURM jobs so the two fits run in parallel.
arm_arg = isempty(ARGS) ? "all" : lowercase(ARGS[1])
if arm_arg in ("1", "all", "arms1")
    fit_arm(A1train, "ARMS1",
        "output_v3-dl-centered/subTotalCombined.jld2",
        "output_v3-dl-centered/subTotalStableCombined.jld2",
        "output_v3-dl-centered/subTotalmcmc1.jld2",
        "output_v3-dl-centered/subTotalmcmc2.jld2")
end
if arm_arg in ("2", "all", "arms2")
    fit_arm(A2train, "ARMS2",
        "output_v3-dl-centered/subTotal2Combined.jld2",
        "output_v3-dl-centered/subTotal2StableCombined.jld2",
        "output_v3-dl-centered/subTotal2mcmc1.jld2",
        "output_v3-dl-centered/subTotal2mcmc2.jld2")
end
