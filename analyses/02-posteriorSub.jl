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
using TexTables
using Statistics
using TidierData
using Measures
using CategoricalArrays
using Clustering

include("../code/loadNClean.jl")
#CSV.write("output_v3-dl-centered/sampledDF.csv", fullDf)
fullDf, sds = loadNclean()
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

# partition data
A1train = innerjoin(fullDf, CSV.read("../data/a1TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1test = innerjoin(fullDf, CSV.read("../data/a1TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2train = innerjoin(fullDf, CSV.read("../data/a2TrFl.csv", DataFrame, header= ["IID"]), on = "IID")
A2test = innerjoin(fullDf, CSV.read("../data/a2TeFl.csv", DataFrame, header= ["IID"]), on = "IID")
A1train = A1train[completecases(A1train), :]
A2train = A2train[completecases(A2train), :]
A1test = A1test[completecases(A1test), :]
A2test = A2test[completecases(A2test), :]
A1Df = vcat(A1train, A2test)
A2Df = vcat(A2train, A2test)
sds[:female] = (1.0, 1.0)
sds[:int] = (1.0, 1.0)
modelVars= [:age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum]
Xtrain = convert(Matrix{Float64}, Matrix(A1train[:, modelVars]))
Xtrain = hcat(ones(size(Xtrain)[1], 1), Xtrain)

Xtrain2 = convert(Matrix{Float64}, Matrix(A2train[:, modelVars]))
Xtrain2 = hcat(ones(size(Xtrain2)[1], 1), Xtrain2)

Xtest = convert(Matrix{Float64}, Matrix(A2Df[:, modelVars]))
Xtest = hcat(ones(size(Xtest)[1], 1), Xtest)

Xtest2 = convert(Matrix{Float64}, Matrix(A1Df[:, modelVars]))
Xtest2 = hcat(ones(size(Xtest2)[1], 1), Xtest2)

y2 = convert(Vector{Float64}, A1Df[:, :nTotal])
y1 = convert(Vector{Float64}, A2Df[:, :nTotal])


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
@load "output_v3-dl-centered/openTotalFullDatamcmc1-v2.jld2" sim model
n1 = length(sim); sim1 = filter(is_full_draw, sim)
@load "output_v3-dl-centered/openTotalFullDatamcmc2-v2.jld2" sim
n2 = length(sim); sim2 = filter(is_full_draw, sim)
@info "Dropped $(n1 - length(sim1) + n2 - length(sim2)) contaminant draws; kept $(length(sim1) + length(sim2))"

# v2.0: find the cluster assignments key robustly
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
    Plots.savefig("output_v3-dl-centered/openTotal/betafinal" * uppercasefirst(string(modelVars[i])) * "postGood.png")
end

betas = fill(NaN, (length(sim1), length(sim1[1][:prior_mean_beta])))
betas2 = fill(NaN, (length(sim2), length(sim2[1][:prior_mean_beta])))

nC1 = [maximum(s[cluster_key]) for s in sim1]
nC2 = [maximum(s[cluster_key]) for s in sim2]
modeK1 = mode(nC1); modeK2 = mode(nC2)
@info "Modal K" sim1=countmap(nC1) sim2=countmap(nC2)


for (i, s) in enumerate(sim1)
    if maximum(s[cluster_key]) == modeK1
        betas[i, :] = mean(reduce(hcat, [betas[:beta] for betas in s[:lik_params]]), dims = 2)
    end
end
for (i, s) in enumerate(sim2)
    if maximum(s[cluster_key]) == modeK2
        betas2[i, :] = mean(reduce(hcat, [betas[:beta] for betas in s[:lik_params]]), dims = 2)
    end
end
# betas = betas[.!any(abs.(betas) , dims=2)[:,1], :]
# betas2 = betas2[.!any(abs.(betas2), dims=2)[:,1], :]
mean(betas .> 0.0, dims = 1)[1,:]
mean(betas2 .> 0.0, dims = 1)[1,:]

qfun(x) = (xf = x[isfinite.(x)]; isempty(xf) ? [NaN, NaN, NaN] : quantile(xf, [0.05, 0.5, 0.95]))
mapslices(qfun, betas, dims =1)'
mapslices(qfun, betas2, dims =1)'

# ARM1, ARM2
#int*,*
#age*,
#female,
#uPosUrg*,*
#uLplanning*,
#uLpers*,*
#uNegUrg,
#bbRR
#bbFS
#bbSum*,*
#
# 5uLplanning was signif in ARMS 1 and 2 and this was the same for conditional as
# well as unconditional inference

for i in 1:length(modelVars)
    vec1 = betas[isfinite.(betas[:, i]), i]
    vec2 = betas2[isfinite.(betas2[:, i]), i]
    if isempty(vec1) && isempty(vec2)
        @warn "No finite posterior draws for $(modelVars[i]); skipping density plot"
        continue
    end
    if !isempty(vec1)
        Plots.density(vec1, title = uppercasefirst(string(modelVars[i])) * " coefficient posterior", label = "ARMS 1", fillopacity = 0.5)
    end
    if !isempty(vec2)
        Plots.density!(vec2, title = uppercasefirst(string(modelVars[i])) * " coefficient posterior", label = "ARMS 2", fillopacity = 0.5)
    end
    #Plots.vline!([ests[i, 1]* 8 * sds[modelVars[i]][2]], label = "slr")
    #Plots.vline!([ests[i, 2]* 8 * sds[modelVars[i]][2]], label = "kmean")
    Plots.xlabel!(L"\hat \beta")
    Plots.savefig("output_v3-dl-centered/openTotal/beta" * uppercasefirst(string(modelVars[i])) * "postGood.png")
end




# conditional on Kn = mode(Kn)
cs = reduce(hcat, [s[cluster_key] for s in sim1])
cs = (maximum(cs, dims = 1) .== mode(maximum(cs, dims= 1)))
ypred, cpred = postPred(Xtest, model, sim1[cs[1,:]][1:100:end])
ypred = ypred'
cpred = cpred'
ypred12, cpred12 = postPred(Xtest2, model, sim1[cs[1,:]][1:100:end])
cpred12 = cpred12'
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

# v3.0 FIX: the old prototype relabel rewrote labels in-place draw-by-draw
# (`col[col .== col[proto]] .= label` inside the label loop), so later labels
# clobbered earlier ones and whole clusters collapsed to a single label --
# downstream varPost then had empty/constant slices (the degenerate ARMS2
# lines at 0 in groupCovarInterval.png). Align each draw's labels to the modal
# (per-subject mode) partition instead: greedy max-overlap one-to-one map.
function align_allocations(Cmat::AbstractMatrix{<:Integer})
    ref = [(occ = filter(!=(0), Cmat[:, j]); isempty(occ) ? 0 : mode(occ)) for j in 1:size(Cmat, 2)]
    labs = sort(unique(ref))
    out = similar(Cmat)
    for s in 1:size(Cmat, 1)
        dlabs = sort(unique(filter(!=(0), Cmat[s, :])))
        M = [sum((Cmat[s, :] .== dl) .& (ref .== rl)) for rl in labs, dl in dlabs]
        mp = Dict{Int,Int}(); usedr = falses(length(labs)); usedd = falses(length(dlabs))
        for _ in 1:min(length(labs), length(dlabs))
            bi = bj = 0; bv = -1
            for i in eachindex(labs), j in eachindex(dlabs)
                if !usedr[i] && !usedd[j] && M[i, j] > bv; bv = M[i, j]; bi = i; bj = j; end
            end
            bv <= 0 && break
            usedr[bi] = usedd[bj] = true; mp[dlabs[bj]] = labs[bi]
        end
        for dl in dlabs; haskey(mp, dl) || (mp[dl] = labs[argmax([sum((Cmat[s, :] .== dl) .& (ref .== rl)) for rl in labs])]); end
        out[s, :] = [get(mp, x, 0) for x in Cmat[s, :]]
    end
    return out, ref
end


cs2 = reduce(hcat, [s[cluster_key] for s in sim2])
# conditional on Kn = modal Kn
cs2 = cs2[:, (maximum(cs2, dims = 1) .== mode(maximum(cs2, dims= 1)))[1,:]]
ypred2, cpred2 = postPred(Xtest2, model, sim2[cs2[1,:]][1:100:end])
ypred2 = ypred2'
cpred = cpred'
ypred22, cpred22 = postPred(Xtest, model, sim2[cs2[1,:]][1:100:end])
cpred22 = cpred22'
mods = [mode(r) for r in eachrow(cs2)]
pmods = mean(cs2 .== mods, dims= 2)[:,1]


# [ ] randindex removing of only first 3 labels
# cpred[cpred .∈ Ref([4,5,6])] .= 0
# cpred2[cpred2 .∈ Ref([4,5,6])] .= 0
# cpred12[cpred12 .∈ Ref([4,5,6])] .= 0
# cpred22[cpred22 .∈ Ref([4,5,6])] .= 0
# cpred22 = cpred22'
# cpred12 = cpred12'


ncomp1 = min(size(cpred12, 2), size(cpred2, 1))
ris = [randindex(cpred12'[c, :], cpred2[c,:]) for c in 1:ncomp1]
ncomp2 = min(size(cpred22, 2), size(cpred, 1))
ris2 = [randindex(cpred22'[c, :], cpred[c,:]) for c in 1:ncomp2]

# remove outlier subjects 2%
Plots.histogram(vec(ypred))
xlims!(-1e4, 1e4)

Plots.histogram(mean(abs.(ypred) .> 1e4, dims = 2) )
filt1 = (0.35 .< mean(ypred .< y1, dims = 2) .< 0.65)[:,1]
filt2 = (0.35 .< mean(ypred2 .< y2, dims = 2) .< 0.65)[:,1]
resids1 = ypred[filt1, :] .- y1[filt1]
resids2 = ypred2[filt2, :] .- y2[filt2]
filt12 = mean(abs.(resids1) .> 30, dims = 2) .> 0.1
filt22 = mean(abs.(resids2) .> 30, dims = 2) .> 0.1
#
filtresids1 = resids1[.!filt12[:, 1], :]
filtresids2 = resids2[.!filt22[:, 1], :]
filtresids1[filtresids1 .< -25] .= -25.0
filtresids1[filtresids1 .> 25] .= 25.0
filtresids2[filtresids2 .< -25] .= -25.0
filtresids2[filtresids2 .> 25] .= 25.0

# resids1/resids2 are now constructed from the filtered draws above.
# (filtered residuals are used below)

# rmse
mse1= mean((filtresids1 ./1.42) .^2, dims = 1)
mse2= mean((filtresids2 ./1.42)  .^2, dims = 1)

# Plots.histogram(vec(mse1), label = "ARMS1 CV SSE", title = "Sum of Squares")
# Plots.histogram!(vec(mse2), label=  "ARMS2 CV SSE")
# Plots.vline!([var(y1), var(y2)], label = "Var(Y)")
# Plots.savefig("output_v3-dl-centered/openTotal/sumofSquares.png")


# pvalue
quantile(vec(mean(ypred[filt1,:] .< y1[filt1,:], dims = 2)), [0, 1])
quantile(vec(mean(ypred2[filt2,:] .< y2[filt2,:], dims = 2)), [0, 1])



# identify the protyptes (all above 86% label consistency)
prototypes2 = []
pc2 = []
for c in sort(unique(mods))
    m = maximum(pmods[mods .== c])
    append!(pc2, m)
    append!(prototypes2, findfirst((pmods  .== m) .& (mods .== c)))
end

# v3.0 FIX: see align_allocations above. (prototypes2/pmods here were computed
# from cs2 -- the TRAIN allocation matrix -- and indexing cpred2 rows with them
# mixed subject sets; align cpred2 to its own modal partition instead.)

# [ ] filter to only high consistency subjects
nmodes = mean(cpred .== reshape([mode(c) for c in eachcol(cpred)], (1, size(cpred, 2))), dims = 1) .> 0.5
nmodes2 = mean(cpred2 .== reshape([mode(c) for c in eachcol(cpred2)], (1, size(cpred2, 2))), dims = 1) .> 0.5
A2Dffil = A2Df[nmodes[1,:], :]
A1Dffil = A1Df[nmodes2[1,:], :]


# v3.0 FIX: align allocation labels to each matrix's own modal partition here,
# in the orientation the varPost loops below consume (rows = draws).
cpred, _ = align_allocations(cpred)
cpred2, _ = align_allocations(cpred2)
@info "Aligned allocations: cpred labels=$(sort(unique(cpred))) cpred2 labels=$(sort(unique(cpred2)))"

#  find mean covariate distributions
varPost = Array{Union{Missing, Float64}}(undef, size(cpred)[1], length(modelVars), length(pc))
for (idx, c) in enumerate(1:length(pc))
  varPost[:, :, idx] = reduce(vcat, [mean(Matrix(A2Dffil[row .== c, modelVars]), dims=  1) for row in eachrow(cpred[:, nmodes[1,:]])])
end
varPost[isnan.(varPost)] .= missing

varPost2 = Array{Union{Missing, Float64}}(undef, size(cpred2)[1], length(modelVars), length(pc2))
for (idx, c) in enumerate(1:length(pc2))
    varPost2[:, :, idx] = reduce(vcat, [mean(Matrix(A1Dffil[row .== c, modelVars]), dims=  1) for row in eachrow(cpred2[:, nmodes2[1,:]])])
end
varPost2[isnan.(varPost2)] .= missing



centers= mapslices(x -> mean(skipmissing(x)), varPost, dims = 1)[1,:,:]
#  match cluasters on posterior mean
centers2= mapslices(x -> mean(skipmissing(x)), varPost2, dims = 1)[1,:,:]


dists = Matrix{Float64}(undef, size(centers)[2], size(centers2)[2])
for (idx, col) in enumerate(eachcol(centers))
    for (idx2, col2) in enumerate(eachcol(centers2))
        dists[idx, idx2] = sum(abs.(col .- col2))
    end
end
#dists[:, 2] .= 3000

nmatch = min(modeK1, modeK2)
matches = Matrix{Int64}(undef, nmatch, 2)
matchDist = Vector{Float64}(undef, nmatch)
for i in 1:nmatch
    coords = argmin(dists)
    matchDist[i] = dists[coords.I[1], coords.I[2]]
    dists[coords.I[1], :] .= 3000
    dists[:, coords.I[2]] .= 3000
    matches[i, :] = [coords.I[1], coords.I[2]]
end

machDF = DataFrame(matches, :auto)
rename!(machDF, [:ARMS1, :ARMS2])
machDF.dist = matchDist
CSV.write("output_v3-dl-centered/openTotal/matches.csv", machDF)





plots = Vector{Plots.Plot}(undef, nmatch)
for clu in 1:nmatch
  # v2.0: tiny clusters can empty the frame inside the @pipe (quantile trim
  # collapses, groupby errors); fall back to a placeholder panel.
  try
    clu1 = matches[clu, 1]
    df1 = @pipe DataFrame(varPost[:, :, clu1], :auto) |>
      rename(_, modelVars) |>
      stack |>
      dropmissing
    df1.ARMS .= "ARMS1"

    clu2 = matches[clu, 2]
    df2 = @pipe DataFrame(varPost2[:, :, clu2], :auto) |>
      rename(_, modelVars) |>
      stack |>
      dropmissing
    df2.ARMS .= "ARMS2"

    @info "Subset $clu covariate panel: matches[$clu]=($clu1,$clu2) rows ARMS1=$(nrow(df1)) ARMS2=$(nrow(df2))"
    (nrow(df1) == 0 || nrow(df2) == 0) && @warn "Subset $clu: a series is EMPTY (all missing/NaN in varPost); check cluster alignment"
    df = vcat(df1, df2)
    df.variable = categorical(string.(df.variable); levels=string.(modelVars), ordered=true)
    # v3.0: (a) drop non-finite and extreme-tail draws per variable x ARMS so a
    # divergent ARMS2 tail cannot set the axis (cf. support-table intervals
    # spanning [-10,23]); (b) DODGE: offset ARMS1/ARMS2 boxes by -/+0.2 around
    # each variable position -- StatsPlots grouped boxplot overlapped them.
    df = @chain df begin
      @group_by(variable, ARMS)
      @filter(isfinite(value))
      @filter(quantile(value, 0.005) <= value <= quantile(value, 0.995))
      @ungroup
    end
    df.x = levelcode.(df.variable) .+ ifelse.(df.ARMS .== "ARMS1", -0.2, 0.2)

    p = StatsPlots.boxplot(df.x, df.value;
      group = df.ARMS,
      xticks = (1:length(modelVars), string.(modelVars)),
      fillalpha = 0.6,
      outliers = false,
      bar_width = 0.35,
      legend = (clu == nmatch - 1),
      legendfont = font(5),
      title = "Subset" * string(clu),
      titlefont = font(10),
      xrotation = 45,
    )
    plots[clu] = p
  catch e
    @warn "Subset $clu covariate panel failed; using placeholder" exception=e
    plots[clu] = plot(title = "Subset" * string(clu) * " (insufficient data)", legend = false)
  end
end

for sp in plots[1:max(0, nmatch - 2)]
    xaxis!(sp, false, font = font(10))
    plot!(sp, legend = false, bottom_margin = -10 * Plots.mm)
end
if nmatch >= 2
  plot!(plots[nmatch - 1], legend = true, legendfont = font(5))
  plot!(plots[nmatch], legend = false)
elseif nmatch == 1
  plot!(plots[1], legend = true)
end

p2 = plot(plots[1:nmatch]..., layout = (ceil(Int, nmatch / 2), 2), xrotation = 45)
Plots.savefig(p2, "output_v3-dl-centered/openTotal/groupCovarInterval.png")


# [ ] find sampling distributions for the Associations...
betas = reduce(hcat, reduce(hcat, [map(x -> x[:beta] ,s[:lik_params]) for s in sim1 if maximum(s[cluster_key]) == modeK1]))'
betas2 = reduce(hcat, reduce(hcat, [map(x -> x[:beta] ,s[:lik_params]) for s in sim2 if maximum(s[cluster_key]) == modeK2]))'

betas= DataFrame(betas, :auto) 
rename!(betas, [:Intercept, :age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum])
betas.Subset = repeat(1:modeK1, Int(size(betas)[1] / modeK1))
 
betas2= DataFrame(betas2, :auto) 
rename!(betas2, [:Intercept, :age, :female, :uPosUrg, :uLplanning, :uLpers, :uNegUrg, :bbRR, :bbFS, :bbSum])
betas2.Subset = repeat(1:modeK2, Int(size(betas2)[1] / modeK2))

betas = stack(betas, Not([:Subset])) |>
    tbl -> filter(row -> !(row.variable in ["Intercept", "female", "age"]), tbl)
betas2 = stack(betas2, Not([:Subset])) |>
    tbl -> filter(row -> !(row.variable in ["Intercept", "female", "age"]), tbl)

betas = @chain betas begin
  @group_by(Subset, variable)
  @filter(value > quantile(value, [0.05]))
  @filter(value < quantile(value, [0.95]))
  @ungroup
end
betas2 = @chain betas2 begin
  @group_by(Subset, variable)
  @filter(value > quantile(value, [0.05]))
  @filter(value < quantile(value, [0.95]))
  @ungroup
end

# @pipe betas |>
#     subset(_, :Subset => x -> x .== 1) |>
#     transform(groupby(_, [:variable, :Subset]), :value => (x-> quantile(x, 0.10)) => :q5) |>
#     transform(groupby(_, [:variable, :Subset]), :value => (x-> quantile(x, 0.9)) => :q95) |>
#     filter(row -> row.q5 < row.value < row.q95, _)
    

plots = Vector{Plots.Plot}(undef, nmatch)
assocVars = [v for v in modelVars if !(v in [:age, :female])]
for clu in 1:nmatch
  # v2.0: see covariate-panel note above; same empty-frame guard.
  try
    df1 = @pipe betas |>
        subset(_, :Subset => x -> x .== matches[clu, 1])
    df1.ARMS .= "ARMS1"
    df2 = @pipe betas2 |>
        subset(_, :Subset => x -> x .== matches[clu, 2])
    df2.ARMS .= "ARMS2"

    df = vcat(df1, df2)
    df.variable = categorical(string.(df.variable); levels=string.(assocVars), ordered=true)
    # v3.0: same dodge + tail filter as the covariate panel above (the 5-95%
    # filter on `betas` pooled over ARMS does not stop one arm's tail).
    df = @chain df begin
      @group_by(variable, ARMS)
      @filter(isfinite(value))
      @filter(quantile(value, 0.005) <= value <= quantile(value, 0.995))
      @ungroup
    end
    df.x = levelcode.(df.variable) .+ ifelse.(df.ARMS .== "ARMS1", -0.2, 0.2)

    p = StatsPlots.boxplot(df.x, df.value;
      group = df.ARMS,
      xticks = (1:length(assocVars), string.(assocVars)),
      fillalpha = 0.6,
      outliers = false,
      bar_width = 0.35,
      legend = (clu == nmatch - 1),
      legendfont = font(5),
      title = "Subset" * string(clu),
      titlefont = font(10),
      xrotation = 45,
    )
    plots[clu] = p
  catch e
    @warn "Subset $clu association panel failed; using placeholder" exception=e
    plots[clu] = plot(title = "Subset" * string(clu) * " (insufficient data)", legend = false)
  end
end

for sp in plots[1:max(0, nmatch - 2)]
    xaxis!(sp, false)
    plot!(sp, bottom_margin = -10 * Plots.mm, legend = false)
end
if nmatch >= 2
  plot!(plots[nmatch - 1], legend = true, legendfont = font(5), bottom_margin = 2 * Plots.mm)
  plot!(plots[nmatch], legend = false, bottom_margin = 2 * Plots.mm)
  xaxis!(plots[nmatch - 1], true, font = font(10))
  xaxis!(plots[nmatch], true, font = font(10))
elseif nmatch == 1
  plot!(plots[1], legend = true)
end

p2 = plot(plots[1:nmatch]..., layout = (ceil(Int, nmatch / 2), 2), xrotation = 45)
Plots.savefig(p2, "output_v3-dl-centered/openTotal/assocBox.png")


ypred, cpred = postPred(Xtrain, model, sim1[cs[1,:]][1:100:end])
ypred, cpred2 = postPred(Xtrain2, model, sim1[cs[1,:]][1:100:end])


A2train.m1c = mapslices(x -> mode(x), cpred2, dims =1)[1,:]
A1train.m1c = mapslices(x -> mode(x), cpred, dims =1)[1,:]
tabulate(A2train[1:1497, :], :m1c, :adhdLevel) |>
    tbl -> write_tex("output_v3-dl-centered/openTotal/adhdcountsm1.tex", tbl)
tabulate(A1train[1:1498, :], :m1c, :adhdLevel) |>
    tbl -> write_tex("output_v3-dl-centered/openTotal/adhdcountsm2.tex", tbl)

