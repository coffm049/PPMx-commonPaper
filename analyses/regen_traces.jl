# Regenerate logPosttrace.png (Figure 2b) from the current combined-fit chains.
#
# No current script writes logPosttrace.png (the copy in paper/figures is from
# the archive era), so this standalone script plots the per-draw :llik stored
# in each draw dict (see 03subTotStableInference.jl, which searches on s[:llik])
# for the two chains loaded by 02-posteriorSub/Full:
#   output_v3-dl-centered/openTotalFullDatamcmc1-v2.jld2  (Chain 1)
#   output_v3-dl-centered/openTotalFullDatamcmc2-v2.jld2  (Chain 2)
# NOTE: these are two chains of the combined fit (verified near-identical
# summaries), not ARMS1/ARMS2 models -- hence the legend labels.
#
# Usage (from analyses/ cwd):
#   julia --project="$HOME/software/ProductPartitionModels.jl/simulations" --threads=2 regen_traces.jl
# Writes: output_v3-dl-centered/openTotal/logPosttrace.png

using Pkg
try
    Pkg.activate(expanduser("~/software/ProductPartitionModels.jl/simulations"))
catch
end
using JLD2, Plots, Statistics
Plots.default(dpi = 300)

files  = ["output_v3-dl-centered/openTotalFullDatamcmc1-v2.jld2",
          "output_v3-dl-centered/openTotalFullDatamcmc2-v2.jld2"]
labels = ["Chain1", "Chain2"]
KEYS   = [:llik, :llk, :loglik, :log_post, :logpost, :lp, :logp]

function logpost_series(path)
    @load path sim
    draws = filter(s -> s isa AbstractDict && haskey(s, :C), sim)
    isempty(draws) && error("no full draws in $path")
    key = nothing
    for k in KEYS
        if haskey(draws[1], k)
            key = k; break
        end
    end
    key === nothing && error("no loglik key among $KEYS in $path; available keys: $(collect(keys(draws[1])))")
    vals = Float64[]
    for s in draws
        v = s[key]
        push!(vals, v isa AbstractArray ? sum(v) : Float64(v))
    end
    keep = isfinite.(vals)
    @info "$path key=$key draws=$(length(vals)) finite=$(sum(keep)) first=$(vals[findfirst(keep)]))"
    return vals[keep]
end

series = [logpost_series(f) for f in files]
plt = plot(xlabel = "MCMC step", ylabel = "log posterior", legend = :topright, alpha = 0.7)
for (i, v) in enumerate(series)
    plot!(plt, v, label = labels[i])
end
# Clip display range to the central 99.8% of pooled draws: isolated single-draw
# excursions (e.g. non-modal-K draws) otherwise dominate the axis. Values are
# unchanged; only the plotting range is clipped.
allv = vcat(series...)
ylims!(plt, quantile(allv, 0.001), quantile(allv, 0.999))
mkpath("output_v3-dl-centered/openTotal")
savefig(plt, "output_v3-dl-centered/openTotal/logPosttrace.png")
@info "wrote output_v3-dl-centered/openTotal/logPosttrace.png"
