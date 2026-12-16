#!/bin/bash
#SBATCH --job-name=splitHalfPPMx-v2.1
#SBATCH --output=logs/splitHalfPPMx-v2.1.out
#SBATCH --error=logs/splitHalfPPMx-v2.1.err
#SBATCH --time=96:00:00
#SBATCH --mem-per-cpu=32G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=coffm049@umn.edu

export PATH="$HOME/software/julia-1.11.7/bin:$PATH"

# v2.1 estimator: use the manually-pulled v2.1 checkout (pull manually on HPC
# before submitting; no auto fetch/pull here to avoid concurrent index.lock races).
# Chains go to output_v3-dl-centered/subTotal{,2}Combined.jld2 and
# subTotal{,2}StableCombined.jld2 (see 01splitHalf-ppmxTot.jl).
if [ "$(git -C ~/software/ProductPartitionModels.jl rev-parse --abbrev-ref HEAD)" != "v2.1" ]; then
  sleep $((RANDOM % 20))
  git -C ~/software/ProductPartitionModels.jl checkout v2.1
fi
cd ~/papers/ABCD-adhd/analyses_v3-dl-centered-repo/analyses

julia 01splitHalf-ppmxTot.jl
