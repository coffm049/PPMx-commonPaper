# Regenerate simulation trace panels for Figure 2 from simulation chain files.
#
# Usage (from analyses/ cwd):
#   julia --project="$HOME/software/ProductPartitionModels.jl/simulations" --threads=2 \
#     regen_sim_traces.jl <chain1.jld2> <chain2.jld2>
#
# Each chain file must contain `sim` (vector of draw dicts with :C assignments
# and a per-draw log-likelihood key such as :llik). Writes:
#   simSubsetSizeTrace.png  (subset sizes per label vs MCMC step, both chains)
#   simLogPostTrace.png     (per-draw log posterior vs MCMC step, both chains)
# Copy both into paper/figures/ as subsetSizeTrace.png / logPosttrace.png.

using Pkg
try
    Pkg.activate(expanduser("~/software/ProductPartitionModels.jl/simulations"))
catch
end
using JLD2, Plots, Statistics, StatsBase
Plots.default(dpi = 300)

length(ARGS) == 2 || error("usage: regen_sim_traces.jl <chain1.jld2> <chain2.jld2>")
files = ARGS
labels = ["Chain1", "Chain2"]
KEYS = [:llik, :llk, :loglik, :log_post, :logpost, :lp, :logp]

function load_draws(path)
    d = Dict()
    JLD2.load(path, d)
    sim = get(d, :sim, nothing)
    sim === nothing && error("no `sim` in $path; keys: $(collect(keys(d)))")
    draws = filter(s -> s isa AbstractDict && haskey(s, :C), sim)
    isempty(draws) && error("no draws with :C in $path; first element keys: $(collect(keys(sim[1])))")
    return draws
end

chains = [load_draws(f) for f in files]
for (i, draws) in enumerate(chains)
    @info "$(files[i]): $(length(draws)) draws, K range $(extrema([maximum(s[:C]) for s in draws]))"
end

# --- Panel (a): subset sizes per label ---
pa = plot(xlabel = "MCMC step", ylabel = "Subset size", legend = :topright, alpha = 0.85)
for (ci, draws) in enumerate(chains)
    maxlab = maximum(maximum(s[:C]) for s in draws)
    for lab in 0:maxlab
        sizes = [count(==(lab), s[:C]) for s in draws]
        plot!(pa, sizes, label = "$(labels[ci])-$lab")
    end
end
savefig(pa, "simSubsetSizeTrace.png")
@info "wrote simSubsetSizeTrace.png"

# --- Panel (b): log posterior per draw ---
function logpost_series(draws, path)
    key = nothing
    for k in KEYS
        haskey(draws[1], k) && (key = k; break)
    end
    key === nothing && error("no loglik key among $KEYS in $path; available: $(collect(keys(draws[1])))")
    vals = Float64[v isa AbstractArray ? sum(v) : Float64(v) for v in (s[key] for s in draws)]
    return vals[isfinite.(vals)]
end

pb = plot(xlabel = "MCMC step", ylabel = "log posterior", legend = :topright, alpha = 0.7)
for (ci, draws) in enumerate(chains)
    plot!(pb, logpost_series(draws, files[ci]), label = labels[ci])
end
savefig(pb, "simLogPostTrace.png")
@info "wrote simLogPostTrace.png"
