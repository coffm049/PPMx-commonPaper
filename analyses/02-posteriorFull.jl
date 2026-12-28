using Pkg
# v2.0: absolute shared env (relative ../../simulations/ resolved to ~/papers/simulations, an empty project).
Pkg.activate(expanduser("~/software/ProductPartitionModels.jl/simulations"))
Pkg.add(["Pipe"])
using Pipe
using JLD2
using KernelDensity
using DataFrames
using Plots

# 300 dpi for the manuscript figures: dpi is a plot attribute in this
# Plots build, read by the GR backend at save time (backends/gr.jl:2092).
Plots.default(dpi=300)
using StatsPlots
using GLM
using LaTeXStrings
using Statistics
using TidierData
using Measures
using CategoricalArrays
using Clustering
using Latexify
using HypothesisTests

include("../code/loadNClean.jl")
#CSV.write("output_v3-dl-centered/sampledDF.csv", fullDf)
fullDf, sds = loadNclean()
fullDf  = CSV.read("output_v3-dl-centered/sampledDF.csv", DataFrame)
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

# combine(groupby(fullDf, :adhdLevel), [:nTotal, :nPicVocab] .=> (x -> mean(skipmissing(x))))

# fullDf = fullDf[fullDf.adhdLevel .∈ Ref([2,3,4]), :]
# fullDf.lTot= log.(0.001 .+ skipmissing(fullDf.nTotal .- minimum(skipmissing(fullDf.nTotal))))

#fullMod = lm(@formula(nPicVocab ~ age + female + uPosUrg + uLplanning + uLpers + bbRR + bbFS + bbSum + uNegUrg + ADHDcomposite), fullDf)
#selMod = lm(@formula(nTotal ~ age + female + uPosUrg + uLplanning + uLpers + bbRR + bbSum + ADHDcomposite), fullDf)
#
# 01sub-ppmxTotFulla.jl
# partition data
A1train = innerjoin(fullDf, CSV.read("../data/a1TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1test = innerjoin(fullDf, CSV.read("../data/a1TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2train = innerjoin(fullDf, CSV.read("../data/a2TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2test = innerjoin(fullDf, CSV.read("../data/a2TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1train = A1train[completecases(A1train), :]
A2train = A2train[completecases(A2train), :]
A1test = A1test[completecases(A1test), :]
A2test = A2test[completecases(A2test), :]
train = vcat(A1train, A2train)
test = vcat(A1test, A2test)
sds[:female] = (1.0, 1.0)
sds[:int] = (1.0, 1.0)
modelVars= [:age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum]
Xtrain = convert(Matrix{Float64}, Matrix(train[:, modelVars]))
Xtrain = hcat(ones(size(Xtrain)[1], 1), Xtrain)

Xtest = convert(Matrix{Float64}, Matrix(test[:, modelVars]))
Xtest = hcat(ones(size(Xtest)[1], 1), Xtest)

y1 = convert(Vector{Float64}, train[:, :nTotal])
y2 = convert(Vector{Float64}, test[:, :nTotal])


#keykey = [
#  :Intercept,
#  :NIHTB_Total,
#  :UPPS_PosUrgency,
#  :NIHTB_List,
#  :NIHTB_Cryst,
#  :Female,
#  :NIHTB_Flanker,
#  :NIHTB_Pattern,
#  :NIHTB_Read,
#  :BISBAS_Reward,
#  :BIS,
#  :NIHTB_Fluid,
#  :UPPS_NegUrgency,
#  :NIHTB_Picture,
#  :BISBAS_Fun,
#  :UPPS_lackPers,
#  :BISBAS_Drive,
#  :ADHD_comp,
#  :NIHTB_PicVocab,
#  :Age,
#  :UPPS_lackPlan,
#  :FID,
#  :NIHTB_Card
#]
##%% LOAD IN

# v2.0: saved chains contain a few contaminant entries (bare lik_param/baseline
# dicts); keep only full per-iteration state dicts.
is_full_draw(s) = s isa AbstractDict && haskey(s, :C) && haskey(s, :prior_mean_beta) &&
    haskey(s, :lik_params) && s[:lik_params] isa AbstractVector && !isempty(s[:lik_params]) &&
    all(lp -> lp isa AbstractDict && haskey(lp, :mu) && haskey(lp, :sig) && haskey(lp, :beta), s[:lik_params])
@load "output_v3-dl-centered/openTotalFull2-v2.jld2" sim model
n1 = length(sim); sim1 = filter(is_full_draw, sim)
@load "output_v3-dl-centered/openTotalFull3-v2.jld2" sim
n2 = length(sim); sim2 = filter(is_full_draw, sim)
@info "Dropped $(n1 - length(sim1) + n2 - length(sim2)) contaminant draws; kept $(length(sim1) + length(sim2))"
sim = vcat(sim1, sim2)

# v2.0: find the cluster assignments key robustly (some .jld2 files use :C, others use alternatives)
cluster_key = if :C in keys(sim1[1])
    :C
elseif :clusters in keys(sim1[1])
    :clusters
elseif :assignments in keys(sim1[1])
    :assignments
elseif :partition in keys(sim1[1])
    :partition
elseif :label in keys(sim1[1])
    :label
else
    error("No cluster key found in sim elements. Available keys: $(collect(keys(sim1[1])))")
end

modelVars= [:age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum]
for i in 1:length(modelVars)
    Plots.density([s[:prior_mean_beta][i] for s in sim1], title = uppercasefirst(string(modelVars[i])) * " coefficient posterior", label = "ARMS 1", fillopacity = 0.5)
    Plots.density!([s[:prior_mean_beta][i] for s in sim2], title = uppercasefirst(string(modelVars[i])) * " coefficient posterior", label = "ARMS 2", fillopacity = 0.5)
    # Plots.vline!([ests[i, 1]* 8 * sds[modelVars[i]][2]], label = "slr")
    # Plots.vline!([ests[i, 2]* 8 * sds[modelVars[i]][2]], label = "kmean")
    Plots.xlabel!(L"\hat \beta")
    Plots.savefig("output_v3-dl-centered/openTotal/betafinal" * uppercasefirst(string(modelVars[i])) * "postMark.png")
end
betas = fill(NaN, (length(sim), length(sim1[1][:prior_mean_beta])))

nC = [maximum(s[cluster_key]) for s in sim]
modeK = mode(nC)
@info "Posterior K distribution" countmap(nC) modeK

for (i, s) in enumerate(sim)
    if maximum(s[cluster_key]) == modeK
      betas[i, :] = s[:prior_mean_beta]
    end
end


betas = betas[.! any(isnan.(betas ), dims = 2)[:,1], :]
round.(mean(betas .> 0.0, dims = 1)[1,:], sigdigits = 2)
# 0.0     Intercept
# 0.11    age
# 0.82    female
# 0.044 * uPos
# 0.86    uLplanning
# 0.56    uLpers
# 0.98  * uNegUrg
# 0.63    bbRR
# 0.67    bbFS
# 0.52    bbSum
[quantile(b, [0.05, 0.95]) for b in eachcol(betas)]
M = DataFrame(round.(reduce(hcat, [quantile(b, [0.05, 0.95]) for b in eachcol(betas)])', digits = 2), :auto)

CSV.write("fullBetasNewFull.csv", M)

for i in 1:length(modelVars)
    Plots.density(betas[:,i], title = uppercasefirst(string(modelVars[i])) * " coefficient posterior", label = "Full")
    Plots.xlabel!(L"\hat \beta")
    Plots.savefig("output_v3-dl-centered/openTotal/beta" * uppercasefirst(string(modelVars[i])) * "postMarkFull.png")
end


# conditional on Kn = mode(Kn)
cs = reduce(hcat, [s[cluster_key] for s in sim])
cs = (maximum(cs, dims = 1) .== modeK)
ypred, cpred = postPred(Xtest, model, sim[cs[1,:]][1:100:end])
ypred = ypred'
cpred = cpred'
mods = [mode(r) for r in eachrow(cpred)]
pmods = mean(cpred .== mods, dims= 2)[:,1]


# identify the protyptes (all above 95% label consistency)
prototypes = []
pc = []
for c in sort(unique(mods))
    m = maximum(pmods[mods .== c])
    append!(pc, m)
    append!(prototypes, findfirst((pmods  .== m) .& (mods .== c)))
end

# relabe all occurences of this individual the same cluster
for (label, proto) in enumerate(prototypes)
    for col in eachcol(cpred)
        col[col .== col[proto]] .= label
    end
end

count_rows = [] 
# subset sizes
for j in 1:size(cpred, 2)
  counts = countmap(cpred[:, j])

  for (value, count) in counts
    push!(count_rows, (Column_Index = j, Value = value, count = count))
  end
end

count_rows = DataFrame(count_rows)

count_rows |>
  x -> groupby(x, :Value) |>
  x -> combine(x,
               :count => (y -> quantile(y, 0.05)) => :fifth,
               :count => (y -> quantile(y, 0.95)) => :ninetyfifth,
               )

count_rows = filter(row -> row.Value != 0, count_rows)  # drop empty new-subset allocation (label 0)
plt = plot(count_rows.Column_Index, count_rows.count, group = count_rows.Value, 
     xlabel = "MCMC step",
     ylabel = "Subset size",
     )
Plots.savefig(plt, "output_v3-dl-centered/openTotal/subsetSizeTrace.png")


# remove outlier subjects 2%
resids = ypred .- y2
resids = convert(Matrix{Union{Float64, Missing}}, resids)
resids[abs.(resids) .> 20] .= missing
# rmse
mse= sqrt.(mean((y1.- mean(y1)) .^2, dims = 1))
mseFull= (sqrt.(mean.(skipmissing.(eachrow(resids.^2))))/ mse) .^2
quantile(mseFull[.! isnan.(mseFull)], [0.05, 0.95])

# rmse Data 0.0.69 -  2.43
# rmse model 1.46
# pvalue
quantile(vec(mean(ypred .< y2, dims = 2)), [0.05, 0.95])
#  0.125
#  0.896

# filter to just 
nmodes = mean(cpred .== reshape([mode(c) for c in eachrow(cpred)], (1679, 1)), dims = 2) .> 0.5
test = vcat(A1test, A2test)
test = test[nmodes[:,1], :]
cpred = cpred[nmodes[:,1], :]


#  find mean covariate distributions
K = length(pc)
varPost = Array{Union{Missing, Float64}}(undef, size(cpred)[2], length(modelVars), K)

for c in 1:K
  mask = cpred .== c
  for idx in 1:size(mask)[2]
    varPost[idx, 1:9, c] = mean(Matrix(test[mask[:, idx], modelVars]), dims = 1)[1,:]
  end
end
varPost[isnan.(varPost)] .= missing
# 2nd dimensino is the variables
centers= mapslices(x -> mean(skipmissing(x)), varPost, dims = 1)[1,:,:]
#  match cluasters on posterior mean

plots = Vector{Plots.Plot}(undef, K)
varPost[isnan.(varPost) .| ismissing.(varPost)] .= 0
# violin!(plots, fill(1, length(varPost[:, 1,1])), varPost[:,1,1])
for clu in 1:K
    df1 = @pipe DataFrame(varPost[:, :, clu], :auto) |> 
      rename(_, modelVars) |>
      stack |>
      dropmissing |>
      transform(groupby(_, :variable), :value => (x-> quantile(x, 0.125)) => :q5, ungroup= true) |>
      transform(groupby(_, :variable), :value => (x-> quantile(x, 0.875)) => :q95, ungroup= true) |>
      filter(row -> row.q5 < row.value < row.q95, _) |>
      transform(groupby(_, :variable), :value => (x-> mean(x)) => :m, ungroup = true) |>
      transform(_, :variable => categorical => :variable) # |>
      # combine(groupby(_, :variable), 
      #     :value => (x -> quantile(x, 0.05)) => :lower,
      #     :value => (x -> quantile(x, 0.95)) => :upper,
      # )
    df1.x = levelcode.(df1.variable)

    p = plot(; xticks = (1:length(levels(df1.variable)), levels(df1.variable)),
            legend=false)
    StatsPlots.boxplot!(p, df1.x, df1.value, fillcolor = :steelblue, title = "Subset" * string(clu), titlefont = font(10), outliers = false)

    plots[clu] = p
end
    #p=@df df1 groupedviolin(:variable, :value, side = :left, label = "ARMS1", outliers=false)
#   # @df df1 scatter!(:variable, :m, label = "ARMS1", side = :left)
    #@df df2 groupedviolin!(:variable, :value, side = :right, label = "ARMS2", outliers=  false)
#   # @df df2 scatter!(:variable, :m, label = "ARMS1", side = :right)


for sp in plots[1:min(3, end)]
    xaxis!(sp, false, font = font(10))
    plot!(sp, legend = false, bottom_margin = -10*Plots.mm)
end
#plot!(plots[9], legend = false, legendfont = font(5))

layout_k = (cld(K, 2), 2)
p2 = plot(plots..., layout = layout_k, xrotation=45)
Plots.savefig(p2, "output_v3-dl-centered/openTotal/groupCovarFull.png")


# [ ] find sampling distributions for the Associations...
betas = DataFrame(reduce(hcat, reduce(hcat, [map(x -> x[:beta] ,s[:lik_params]) for s in sim if maximum(s[cluster_key]) == modeK]))', :auto) |>
  tbl -> rename!(tbl, [:x2, :x3, :x4, :x5, :x6, :x7, :x8, :x9, :x10] .=> modelVars)
betas.Subset = repeat(1:K, Int(size(betas)[1]/ K))
 
betas = stack(betas, Not([:Subset])) |>
    tbl -> filter(row -> !(row.variable in ["x1"]), tbl)

betas = @chain betas begin
  @group_by(Subset, variable)
  @filter(value > quantile(value, [0.05]))
  @filter(value < quantile(value, [0.95]))
  @ungroup
end

plots = Vector{Plots.Plot}(undef, K)
for clu in 1:K
    df1 = @pipe betas |>
        subset(_, :Subset => x -> x .== clu) 
    #filter(row -> row.variable != "x10")
    
    p = plot(; xticks = (1:length(levels(df1.variable)), levels(df1.variable)),
             legend=false)
    StatsPlots.boxplot!(p, df1.variable, df1.value, fillcolor = :steelblue, title = "Subset" * string(clu), titlefont = font(10), outliers = false)
    plot!(p, title = "Subset" * string(clu), titlefont = font(10))
    plots[clu] = p
end

for sp in plots
    plot!(sp, legend = false)
    xaxis!(sp, true, font = font(10))
end
p2 = plot(plots..., layout = layout_k, xrotation = 45, margin = -3mm)
Plots.savefig(p2, "output_v3-dl-centered/openTotal/assocBoxFull.png")

dataDir = "/projects/standard/feczk001/shared/projects/FEZ_USERS/feczk001/UPPS_ABCD_FRF/code/jacob/"
# FRF labels
outcome = :nList
filepaths = [
  dataDir * "ADHDscores_list_ARMS1_merged.csv",
  dataDir * "ADHDscores_list_ARMS2_merged.csv"]
partitionLabel = "Li"
modelName = "List"

frfLabels = reduce(vcat, [CSV.read(f, DataFrame; select = ["subjectkey", "community"]) for f in filepaths])
rename!(frfLabels, ["IID", "frfLabel"])

train = leftjoin(train, frfLabels, on = "IID")
test = leftjoin(test, frfLabels, on = "IID")

xhips = fill(NaN, size(cpred, 2))
for i in 1:size(cpred, 2)
  pairs = [(cpred[j, i], test.frfLabel[j]) for j in 1:size(cpred, 1)
           if cpred[j, i] != 0 && !ismissing(test.frfLabel[j])]
  if isempty(pairs)
    continue
  end

  preds = sort(unique(first.(pairs)))
  truths = sort(unique(last.(pairs)))
  contig = countmap(pairs)
  matrix = [get(contig, (p, t), 0) for p in preds, t in truths]

  # Drop all-zero rows/columns; ChisqTest requires a positive table.
  matrix = matrix[vec(sum(matrix, dims=2)) .> 0, vec(sum(matrix, dims=1)) .> 0]

  if size(matrix, 1) >= 2 && size(matrix, 2) >= 2 && sum(matrix) > 0
    xhips[i] = pvalue(ChisqTest(matrix))
  end
end

frf_idx = findall(!ismissing, test.frfLabel)
frf_labels = Int.(test[frf_idx, :frfLabel])
if any(!isnan, xhips)
  quantile(filter(!isnan, xhips), [0.05, 0.95])
end

# RI comparison
quantile([Clustering.randindex(s, test.ADHD1)[2] for s in eachcol(cpred)], [0.05, 0.95]) # 0.48 - 0.52
quantile([Clustering.randindex(s, test.ADHD2)[2] for s in eachcol(cpred)], [0.05, 0.95]) # 0.47 - 0.51
quantile([Clustering.randindex(s, test.ADHD3)[2] for s in eachcol(cpred)], [0.05, 0.95]) # 0.42 - 0.50
quantile([Clustering.randindex(s, test.ADHD4)[2] for s in eachcol(cpred)], [0.05, 0.95]) # 0.37 - 0.50
if !isempty(frf_idx)
  quantile([Clustering.randindex(s[frf_idx], frf_labels)[2] for s in eachcol(cpred)], [0.05, 0.95]) # 0.52 - 0.67
end

gcounts = fill(NaN, (size(cpred)[2], K))

for i in 1:size(cpred)[2]
  cs = collect(values(sort(delete!(countmap(cpred[:, i]), 0))))
  gcounts[i, 1:min(length(cs), K)] = cs[1:min(length(cs), K)]
end

safe_q(v) = isempty(v) ? [missing, missing] : quantile(v, [0.05, 0.95])
[safe_q(filter(!isnan, c)) for c in eachcol(gcounts)]

# v3.0: redo box plots (overwrites earlier outputs)
# 1) Subset posterior distributions of covariates: single (non-faceted) grouped boxplot,
#    different colour per subset, not faceted.
covarLong = DataFrame(variable=String[], subset=String[], value=Float64[])
for c in 1:K, (v, var) in enumerate(modelVars)
    vals = filter(isfinite, collect(skipmissing(varPost[:, v, c])))
    append!(covarLong, DataFrame(variable=fill(string(var), length(vals)),
                                 subset=fill("Subset "*string(c), length(vals)),
                                 value=vals))
end
covarLong.variable = categorical(covarLong.variable; ordered=true, levels=string.(modelVars))
covarLong.subset  = categorical(covarLong.subset;  ordered=true,
                                levels=["Subset "*string(c) for c in 1:K])
# v3.0: same dodge as 02-posteriorSub.jl -- offset each subset's box around its
# variable position so subset distributions do not overplot each other.
covarLong.subsetIdx = [parse(Int, split(string(s), " ")[end]) for s in covarLong.subset]
covarLong.x = levelcode.(covarLong.variable) .+ (covarLong.subsetIdx .- (K + 1) / 2) .* 0.36
pCov = StatsPlots.boxplot(covarLong.x, covarLong.value;
                         group=covarLong.subset,
                         xticks=(1:length(modelVars), string.(modelVars)),
                         xrotation=45, legend=:outerright, bar_width=0.35,
                         outliers=false, palette=:tab20, ylabel="posterior mean",
                         title="Subset posterior distributions of covariates")
Plots.savefig(pCov, "output_v3-dl-centered/openTotal/groupCovarFull.png")

# 2) Posterior distribution of associations: proper box plot, one box per variable per subset,
#    no spurious extra boxes. `betas` is the long table (Subset, variable, value).
assocBetas = deepcopy(betas)
assocBetas.variable = categorical(string.(assocBetas.variable); ordered=true,
                                  levels=string.(modelVars))
assocBetas.Subset = Int.(assocBetas.Subset)
assocPlots = Vector{Plots.Plot}(undef, K)
for clu in 1:K
    df1 = filter(row -> row.Subset == clu, assocBetas)
    p = StatsPlots.boxplot(string.(df1.variable), df1.value; fillcolor=:steelblue,
                           xrotation=45, legend=false, outliers=false,
                           title="Subset "*string(clu))
    assocPlots[clu] = p
end
pAssoc = plot(assocPlots..., layout=layout_k)
Plots.savefig(pAssoc, "output_v3-dl-centered/openTotal/assocBoxFull.png")
 # [57.35, 294.3]
 # [22.700000000000003, 89.29999999999998]
 # [7.3500000000000005, 27.0]
 # [5.0, 354.65]
 # [55.0, 281.6]
