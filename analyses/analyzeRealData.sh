#!/bin/bash
#SBATCH --job-name=analyzeRealData
#SBATCH --output=logs/analyzeRealData-%j.out
#SBATCH --error=logs/analyzeRealData-%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=coffm049@umn.edu

set -euo pipefail

ANALYSIS_DIR="$HOME/papers/ABCD-adhd/analyses_v3-dl-centered"
SIMULATIONS_DIR="$HOME/software/ProductPartitionModels.jl/simulations"

cd "$ANALYSIS_DIR"
mkdir -p logs output_v3-dl-centered

export PATH="$HOME/software/julia-1.11.7/bin:$PATH"
export R_HOME="/projects/standard/gdc/public/envs/r-salso/lib/R"
export LD_PRELOAD="/projects/standard/gdc/public/envs/MASH/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$R_HOME/lib:$R_HOME/lib/R/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$R_HOME/bin:$PATH"

REQUIRED_OUTPUTS=(
    "$ANALYSIS_DIR/output_v3-dl-centered/openTotalFullDatamcmc1-v2.jld2"
    "$ANALYSIS_DIR/output_v3-dl-centered/openTotalFullDatamcmc2-v2.jld2"
    "$ANALYSIS_DIR/output_v3-dl-centered/openTotalFull2-v2.jld2"
    "$ANALYSIS_DIR/output_v3-dl-centered/openTotalFull3-v2.jld2"
)

# If submitted before fitRealData.sh has finished (manual submission without a
# Slurm dependency), wait here for the fit jobs and their outputs instead of
# exiting. When queued via fitRealData.sh's --dependency=afterok, the fits are
# already complete and this loop passes immediately.
wait_attempt=0
max_wait_attempts=288 # 288 x 300s = 24h of waiting
while true; do
    missing_outputs=()
    for required in "${REQUIRED_OUTPUTS[@]}"; do
        [ -f "$required" ] || missing_outputs+=("$required")
    done
    active_fits=$(squeue -u "$USER" -h -o %j 2>/dev/null | grep -c '^fitRealData$' || true)
    if [ "${#missing_outputs[@]}" -eq 0 ] && [ "$active_fits" -eq 0 ]; then
        break
    fi
    wait_attempt=$((wait_attempt + 1))
    if [ "$wait_attempt" -gt "$max_wait_attempts" ]; then
        echo "ERROR: timed out after 24h waiting for fitRealData outputs. Missing:"
        printf '  %s\n' "${missing_outputs[@]}"
        exit 1
    fi
    echo "[$(date '+%F %T')] Waiting for fitRealData to finish (attempt $wait_attempt/$max_wait_attempts): $active_fits fit job(s) active, ${#missing_outputs[@]} output(s) missing."
    sleep 300
done
echo "All fit outputs present; proceeding with analysis."

if [ "$(git -C ~/software/ProductPartitionModels.jl rev-parse --abbrev-ref HEAD)" != "v2.1" ]; then
    echo "Switching ProductPartitionModels.jl to v2.1 branch..."
    git -C ~/software/ProductPartitionModels.jl checkout v2.1
fi

echo "=== Running subject profiles ==="
julia --threads=2 09-subjectProfiles-combinedShrunkK5.jl

echo "=== Running comparison baselines ==="
julia --project="$SIMULATIONS_DIR" 06-baselines-ABCD.jl

echo "=== Running posterior analysis ==="
julia --project="$SIMULATIONS_DIR" --threads=2 02-posteriorFull.jl
julia --project="$SIMULATIONS_DIR" --threads=2 02-posteriorSub.jl

if [ -f "$ANALYSIS_DIR/output_v3-dl-centered/subTotalStableCombined.jld2" ] && \
   [ -f "$ANALYSIS_DIR/output_v3-dl-centered/subTotal2StableCombined.jld2" ] && \
   [ -f "$ANALYSIS_DIR/output_v3-dl-centered/subTotalCombined.jld2" ] && \
   [ -f "$ANALYSIS_DIR/output_v3-dl-centered/subTotal2Combined.jld2" ]; then
    julia --project="$SIMULATIONS_DIR" --threads=2 03subTotStableInference.jl
else
    echo "WARNING: subTotal*.jld2 inputs not found. Skipping 03subTotStableInference."
fi

julia --project="$SIMULATIONS_DIR" --threads=2 07-subjectDeviance-ABCD.jl

echo "=== Collecting real-data metrics ==="
julia --project="$SIMULATIONS_DIR" collect_real_metrics.jl

test -f "$ANALYSIS_DIR/output_v3-dl-centered/baselines/frftotalComparison.csv" || {
    echo "Expected baseline output was not produced: output_v3-dl-centered/baselines/frftotalComparison.csv"
    exit 1
}

echo "=== Generating R figures ==="
Rscript covariateDist-ABCD.R

if command -v quarto &>/dev/null; then
    echo "=== Rendering Quarto presentation (optional) ==="
    quarto render vizReal.qmd --to revealjs --output-dir output_v3-dl-centered/presentations ||         echo "WARNING: Quarto render failed; figures/tables already generated."
else
    echo "WARNING: quarto not found; skipping optional presentation render."
fi

echo "=== REAL DATA ANALYSIS COMPLETE ==="
